"""8-bit Baseline vs HDR-IRNet detector wrappers built on torchvision."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.fcos import FCOSClassificationHead

from .hdr_layer import LearnableHDRLayer, build_hdr_layer


class UltralyticsYOLODetector(nn.Module):
    """Torchvision-compatible wrapper around an Ultralytics YOLO DetectionModel."""

    def __init__(
        self,
        model_name: str,
        num_classes: int,
        *,
        pretrained_backbone: bool = True,
        freeze_backbone: bool = False,
        conf_thres: float = 0.01,
        iou_thres: float = 0.65,
        max_det: int = 300,
    ) -> None:
        super().__init__()
        try:
            from ultralytics import YOLO
            from ultralytics.nn.tasks import DetectionModel
            from ultralytics.utils.loss import v8DetectionLoss
        except ImportError as exc:
            raise ImportError(
                "YOLO backbone requires 'ultralytics'. Install with: pip install ultralytics"
            ) from exc

        self.model_name = model_name
        self.num_classes = int(num_classes)
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.max_det = int(max_det)

        cfg_name = model_name if model_name.endswith(".yaml") else f"{model_name}.yaml"
        pt_name = model_name if model_name.endswith(".pt") else f"{model_name}.pt"

        yolo_model = DetectionModel(cfg=cfg_name, ch=3, nc=self.num_classes, verbose=False)
        if pretrained_backbone:
            pretrained_yolo = YOLO(pt_name)
            yolo_model.load(pretrained_yolo.model)

        if not hasattr(yolo_model, "args") or yolo_model.args is None or not hasattr(yolo_model.args, "box"):
            yolo_model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)

        if freeze_backbone:
            # Freeze first 10 modules (CSPDarknet backbone) while keeping neck+head trainable
            for idx, m in enumerate(yolo_model.model):
                if idx < 10:
                    for p in m.parameters():
                        p.requires_grad = False

        self.yolo_model = yolo_model
        self._v8_loss_cls = v8DetectionLoss
        self.criterion = v8DetectionLoss(self.yolo_model)
        self._criterion_device = next(self.yolo_model.parameters()).device

    @staticmethod
    def _pad_batch(images: List[torch.Tensor]) -> Tuple[torch.Tensor, int, int, List[Tuple[int, int]]]:
        orig_sizes = [(int(im.shape[-2]), int(im.shape[-1])) for im in images]
        max_h = max(h for h, _ in orig_sizes)
        max_w = max(w for _, w in orig_sizes)
        pad_h = ((max_h + 31) // 32) * 32
        pad_w = ((max_w + 31) // 32) * 32

        padded = []
        for im in images:
            h, w = int(im.shape[-2]), int(im.shape[-1])
            if h != pad_h or w != pad_w:
                im = F.pad(im, (0, pad_w - w, 0, pad_h - h), value=0.0)
            padded.append(im)
        return torch.stack(padded, dim=0), pad_h, pad_w, orig_sizes

    def forward(
        self,
        images: List[torch.Tensor],
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
    ):
        batch_img, pad_h, pad_w, orig_sizes = self._pad_batch(images)
        device = batch_img.device
        bsz = batch_img.shape[0]

        if self.training and targets is not None:
            batch_idx_list = []
            cls_list = []
            bboxes_list = []
            for img_i, tgt in enumerate(targets):
                boxes = tgt["boxes"]
                labels = tgt["labels"]
                if boxes.numel() == 0:
                    continue
                cx = (boxes[:, 0] + boxes[:, 2]) * 0.5 / float(pad_w)
                cy = (boxes[:, 1] + boxes[:, 3]) * 0.5 / float(pad_h)
                bw = (boxes[:, 2] - boxes[:, 0]).clamp(min=1e-3) / float(pad_w)
                bh = (boxes[:, 3] - boxes[:, 1]).clamp(min=1e-3) / float(pad_h)
                norm_xywh = torch.stack([cx, cy, bw, bh], dim=1).clamp(0.0, 1.0)

                batch_idx_list.append(torch.full((boxes.shape[0],), img_i, device=device, dtype=torch.float32))
                cls_list.append((labels - 1).clamp(min=0, max=self.num_classes - 1).float().view(-1, 1))
                bboxes_list.append(norm_xywh.float())

            if batch_idx_list:
                batch_dict = {
                    "img": batch_img,
                    "batch_idx": torch.cat(batch_idx_list, dim=0),
                    "cls": torch.cat(cls_list, dim=0),
                    "bboxes": torch.cat(bboxes_list, dim=0),
                }
            else:
                batch_dict = {
                    "img": batch_img,
                    "batch_idx": torch.zeros((0,), device=device, dtype=torch.float32),
                    "cls": torch.zeros((0, 1), device=device, dtype=torch.float32),
                    "bboxes": torch.zeros((0, 4), device=device, dtype=torch.float32),
                }

            def _to_fp32(obj):
                if isinstance(obj, torch.Tensor):
                    return obj.float()
                if isinstance(obj, dict):
                    return {k: _to_fp32(v) for k, v in obj.items()}
                if isinstance(obj, (list, tuple)):
                    return type(obj)(_to_fp32(v) for v in obj)
                return obj

            # v8DetectionLoss is not an nn.Module: rebuild it on the model's current device
            if self._criterion_device != device:
                self.criterion = self._v8_loss_cls(self.yolo_model)
                self._criterion_device = device

            preds = self.yolo_model(batch_img)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                preds_fp32 = _to_fp32(preds)
                total_loss, _ = self.criterion(preds_fp32, batch_dict)
            return {"yolo_loss": total_loss.sum() / float(max(bsz, 1))}

        try:
            from ultralytics.utils.nms import non_max_suppression
        except ImportError:
            from ultralytics.utils.ops import non_max_suppression

        raw_preds = self.yolo_model(batch_img)
        pred_tensor = raw_preds[0] if isinstance(raw_preds, (list, tuple)) else raw_preds
        if isinstance(pred_tensor, dict):
            pred_tensor = next(
                v for v in pred_tensor.values() if isinstance(v, torch.Tensor)
            )
        dets = non_max_suppression(
            pred_tensor.float(),
            conf_thres=self.conf_thres,
            iou_thres=self.iou_thres,
            max_det=self.max_det,
        )
        outputs: List[Dict[str, torch.Tensor]] = []
        for det, (orig_h, orig_w) in zip(dets, orig_sizes):
            if det is None or len(det) == 0:
                outputs.append(
                    {
                        "boxes": torch.zeros((0, 4), device=device, dtype=torch.float32),
                        "scores": torch.zeros((0,), device=device, dtype=torch.float32),
                        "labels": torch.zeros((0,), device=device, dtype=torch.int64),
                    }
                )
                continue
            boxes = det[:, :4].clone()
            boxes[:, 0::2] = boxes[:, 0::2].clamp(0.0, float(orig_w))
            boxes[:, 1::2] = boxes[:, 1::2].clamp(0.0, float(orig_h))
            outputs.append(
                {
                    "boxes": boxes,
                    "scores": det[:, 4].float(),
                    "labels": det[:, 5].long() + 1,
                }
            )
        return outputs


def build_torchvision_detector(
    backbone_name: str,
    num_classes: int,
    *,
    pretrained_backbone: bool = True,
    freeze_backbone: bool = False,
    trainable_backbone_layers: int = 5,
    min_size: int = 640,
    max_size: int = 800,
) -> nn.Module:
    """Build a torchvision object detector configured for FLIR thermal resolution."""
    total_classes = num_classes + 1  # +1 for background class 0
    weights_backbone = "DEFAULT" if pretrained_backbone else None

    if backbone_name == "fasterrcnn_mobilenet_v3_large_fpn":
        model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
            weights=None,
            weights_backbone=weights_backbone,
            trainable_backbone_layers=0 if freeze_backbone else trainable_backbone_layers,
            min_size=min_size,
            max_size=max_size,
        )
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, total_classes)

    elif backbone_name == "fasterrcnn_resnet50_fpn_v2":
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(
            weights=None,
            weights_backbone=weights_backbone,
            trainable_backbone_layers=0 if freeze_backbone else trainable_backbone_layers,
            min_size=min_size,
            max_size=max_size,
        )
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, total_classes)

    elif backbone_name == "fcos_resnet50_fpn":
        model = torchvision.models.detection.fcos_resnet50_fpn(
            weights=None,
            weights_backbone=weights_backbone,
            trainable_backbone_layers=0 if freeze_backbone else trainable_backbone_layers,
            min_size=min_size,
            max_size=max_size,
        )
        in_channels = model.backbone.out_channels
        num_anchors = model.head.classification_head.num_anchors
        model.head.classification_head = FCOSClassificationHead(
            in_channels=in_channels,
            num_anchors=num_anchors,
            num_classes=total_classes,
        )
    elif backbone_name.startswith("yolo"):
        del trainable_backbone_layers, min_size, max_size
        return UltralyticsYOLODetector(
            model_name=backbone_name,
            num_classes=num_classes,
            pretrained_backbone=pretrained_backbone,
            freeze_backbone=freeze_backbone,
        )

    else:
        raise ValueError(f"Unsupported detector backbone: {backbone_name}")

    if freeze_backbone:
        for param in model.backbone.parameters():
            param.requires_grad = False

    return model


class Baseline8BitDetector(nn.Module):
    """Standard 8-bit baseline wrapper (expects [3, H, W] float tensors in [0, 1])."""

    def __init__(self, detector: nn.Module) -> None:
        super().__init__()
        self.detector = detector

    def forward(
        self,
        images: List[torch.Tensor],
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
    ):
        return self.detector(images, targets)

    def parameter_groups(
        self,
        lr_hdr: float,
        lr_detector: float,
        lr_spatial_unet: Optional[float] = None,
    ) -> List[dict]:
        del lr_hdr, lr_spatial_unet
        params = [p for p in self.detector.parameters() if p.requires_grad]
        return [{"params": params, "lr": lr_detector}]


class HDRIRNetDetector(nn.Module):
    """HDR-IRNet: Learnable 14/16-bit HDR frontend + standard RGB object detector."""

    def __init__(
        self,
        hdr_layer: LearnableHDRLayer,
        detector: nn.Module,
        *,
        freeze_detector: bool = False,
    ) -> None:
        super().__init__()
        self.hdr_layer = hdr_layer
        self.detector = detector
        self.freeze_detector = bool(freeze_detector)
        if self.freeze_detector:
            for p in self.detector.parameters():
                p.requires_grad = False

    def train(self, mode: bool = True) -> "HDRIRNetDetector":
        super().train(mode)
        if self.freeze_detector:
            # Keep detector in train mode for Faster R-CNN loss computation,
            # but freeze any BatchNorm running statistics inside the detector.
            for m in self.detector.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self

    def encode_pseudo_rgb(self, raw_images: List[torch.Tensor]) -> List[torch.Tensor]:
        """Convert list of [1, H, W] raw 14/16-bit frames into differentiable [3, H, W] tensors."""
        batch = torch.stack([im if im.ndim == 3 else im.unsqueeze(0) for im in raw_images], dim=0)
        # Keep HDR frontend in FP32 to preserve 14/16-bit dynamic range precision under AMP
        with torch.amp.autocast(device_type=batch.device.type, enabled=False):
            pseudo_rgb = self.hdr_layer(batch.float())
        return [pseudo_rgb[i] for i in range(pseudo_rgb.shape[0])]

    def forward(
        self,
        raw_images: List[torch.Tensor],
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
    ):
        rgb_images = self.encode_pseudo_rgb(raw_images)
        return self.detector(rgb_images, targets)

    def parameter_groups(
        self,
        lr_hdr: float,
        lr_detector: float,
        lr_spatial_unet: Optional[float] = None,
    ) -> List[dict]:
        spatial_ids = set()
        spatial_params = []
        if getattr(self.hdr_layer, "spatial_unet", None) is not None:
            for p in self.hdr_layer.spatial_unet.parameters():
                if p.requires_grad:
                    spatial_ids.add(id(p))
                    spatial_params.append(p)
        hdr_params = [
            p for p in self.hdr_layer.parameters()
            if p.requires_grad and id(p) not in spatial_ids
        ]
        det_params = [p for p in self.detector.parameters() if p.requires_grad]
        groups = []
        if hdr_params:
            groups.append({"params": hdr_params, "lr": lr_hdr})
        if spatial_params:
            unet_lr = float(lr_spatial_unet) if lr_spatial_unet is not None else min(float(lr_hdr), 1e-3)
            groups.append({"params": spatial_params, "lr": unet_lr})
        if det_params:
            groups.append({"params": det_params, "lr": lr_detector})
        return groups


def build_detector_experiment(
    *,
    variant: str,
    num_classes: int,
    backbone_name: str = "fasterrcnn_mobilenet_v3_large_fpn",
    pretrained_backbone: bool = True,
    freeze_backbone: bool = False,
    freeze_detector: bool = False,
    trainable_backbone_layers: int = 5,
    min_size: int = 640,
    max_size: int = 800,
    hdr_kwargs: Optional[dict] = None,
) -> Tuple[nn.Module, str]:
    """Factory returning (model, dataset_mode) for '8bit_minmax', '8bit_clahe', '8bit_jpg', or 'hdr_irnet'."""
    detector = build_torchvision_detector(
        backbone_name=backbone_name,
        num_classes=num_classes,
        pretrained_backbone=pretrained_backbone,
        freeze_backbone=freeze_backbone,
        trainable_backbone_layers=trainable_backbone_layers,
        min_size=min_size,
        max_size=max_size,
    )
    if variant == "hdr_irnet":
        hdr = build_hdr_layer(hdr_kwargs)
        return HDRIRNetDetector(hdr, detector, freeze_detector=freeze_detector), "16bit"

    if variant in {"8bit_minmax", "8bit_clahe", "8bit_jpg"}:
        return Baseline8BitDetector(detector), variant

    raise ValueError(f"Unknown experiment variant: {variant}")
