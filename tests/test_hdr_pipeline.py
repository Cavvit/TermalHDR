"""Unit & integration tests for TermalHDR (14/16-bit IO, FLIR loader, HDR-IRNet gradients)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from termalhdr.data import (
    FLIRThermalDataset,
    discover_flir_splits,
    export_flir_to_yolo,
    generate_synthetic_flir_dataset,
    read_raw_thermal,
    to_8bit_clahe,
    to_8bit_minmax,
    write_16bit_tiff,
)
from termalhdr.data.flir_adas import detection_collate_fn
from termalhdr.eval import (
    compute_detection_classification_metrics,
    compute_map_metrics,
    save_confusion_matrix_plot,
    verify_hdr_gradient_flow,
)
from termalhdr.models import LearnableHDRLayer, build_detector_experiment


def test_16bit_tiff_preserves_dynamic_range_and_rejects_8bit(tmp_path: Path) -> None:
    arr = np.array([[100, 4500], [9200, 16300]], dtype=np.uint16)
    tiff_path = write_16bit_tiff(tmp_path / "sample14.tiff", arr)

    raw, info = read_raw_thermal(tiff_path, require_high_bit=True, return_info=True)
    assert raw.dtype == np.float32
    assert np.allclose(raw, arr.astype(np.float32))
    assert info.inferred_bits == 14
    assert info.dynamic_range == pytest.approx(16200.0)

    jpg_path = tmp_path / "sample8.jpg"
    cv2.imwrite(str(jpg_path), np.array([[10, 100], [200, 250]], dtype=np.uint8))
    with pytest.raises(ValueError, match="8-bit image rejected"):
        read_raw_thermal(jpg_path, require_high_bit=True)


def test_8bit_quantizers_shape_and_bounds() -> None:
    raw = np.linspace(4000.0, 15000.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    mm = to_8bit_minmax(raw)
    cl = to_8bit_clahe(raw)
    assert mm.shape == (3, 64, 64)
    assert cl.shape == (3, 64, 64)
    assert 0.0 <= mm.min() <= mm.max() <= 1.0
    assert 0.0 <= cl.min() <= cl.max() <= 1.0


def test_learnable_hdr_layer_gradient_flow() -> None:
    layer = LearnableHDRLayer(num_bands=6, norm_mode="quantile_dual", use_log_branch=True)
    x = torch.rand(2, 1, 64, 64) * 14000.0 + 1000.0
    out = layer(x)
    assert out.shape == (2, 3, 64, 64)
    assert float(out.detach().min()) >= 0.0 and float(out.detach().max()) <= 1.0

    loss = out.mean() + (out[:, 0] - out[:, 1]).pow(2).mean() + 0.01 * layer.regularization_loss()
    loss.backward()
    assert layer.raw_k.grad is not None and layer.raw_k.grad.abs().sum().item() > 0.0
    assert layer.b.grad is not None and layer.b.grad.abs().sum().item() > 0.0
    assert layer.proj.weight.grad is not None and layer.proj.weight.grad.abs().sum().item() > 0.0
    assert layer.scene_mlp is not None
    assert layer.scene_mlp[2].weight.grad is not None and layer.scene_mlp[2].weight.grad.abs().sum().item() > 0.0


def test_hdr_v3_hotspot_immunity_and_bounded_thresholds() -> None:
    layer = LearnableHDRLayer(
        num_bands=8,
        norm_mode="quantile_dual",
        q_low=0.01,
        q_high=0.99,
        b_min=0.05,
        b_max=0.95,
        use_scene_adaptive=True,
    )
    # Construct identical scene body [7000, 8200]; inject extreme 65000 DN hotspot in 0.2% pixels
    base = torch.linspace(7000.0, 8200.0, 64 * 64, dtype=torch.float32).view(1, 1, 64, 64)
    with_hotspot = base.clone()
    with_hotspot[0, 0, :3, :3] = 65000.0  # 9 / 4096 = 0.22% extreme hot spike

    norm_clean = layer.normalize(base)
    norm_hot = layer.normalize(with_hotspot)
    # Scene body (excluding top/bottom 2%) must NOT be crushed by the 65000 DN spike
    body_mask = (base > 7050.0) & (base < 8150.0)
    assert float((norm_clean[body_mask] - norm_hot[body_mask]).abs().max()) < 0.01

    # Extreme raw logits must remain strictly inside [0.05, 0.95]
    with torch.no_grad():
        layer.b.fill_(-100.0)
    assert float(layer.thresholds().min()) >= 0.05 - 1e-6
    with torch.no_grad():
        layer.b.fill_(100.0)
    assert float(layer.thresholds().max()) <= 0.95 + 1e-6

    # Regularizer penalizes collapsed thresholds; threshold gap term is zero when well separated
    layer_fresh = LearnableHDRLayer(num_bands=8, min_band_gap=0.05)
    assert float(layer.regularization_loss()) > float(layer_fresh.regularization_loss())
    layer_gap_only = LearnableHDRLayer(num_bands=8, min_band_gap=0.05, proj_decorr_weight=0.0, rgb_corr_weight=0.0)
    assert float(layer_gap_only.regularization_loss()) == pytest.approx(0.0)


def test_synthetic_flir_dataset_and_yolo_export(tmp_path: Path) -> None:
    ds_root = generate_synthetic_flir_dataset(
        tmp_path / "FLIR_SYNTH", num_train=4, num_val=2, height=128, width=160, seed=7
    )
    splits = discover_flir_splits(ds_root)
    assert "train" in splits and "val" in splits
    assert splits["train"].tiff_dir is not None

    ds_16 = FLIRThermalDataset(splits["train"].split_dir, mode="16bit", target_classes=["person", "bike", "car"])
    ds_8 = FLIRThermalDataset(splits["train"].split_dir, mode="8bit_minmax", target_classes=["person", "bike", "car"])
    assert len(ds_16) == len(ds_8)

    im16, tgt16 = ds_16[0]
    im8, _ = ds_8[0]
    assert im16.shape == (1, 128, 160)
    assert im8.shape == (3, 128, 160)
    assert tgt16["boxes"].shape[1] == 4

    stats = export_flir_to_yolo(splits["train"].split_dir, tmp_path / "yolo_labels")
    assert stats["images"] == 4
    assert stats["boxes"] > 0


def test_hdr_irnet_vs_baseline_forward_backward(tmp_path: Path) -> None:
    ds_root = generate_synthetic_flir_dataset(
        tmp_path / "FLIR_DET", num_train=2, num_val=2, height=256, width=320, seed=11
    )
    splits = discover_flir_splits(ds_root)

    ds_16 = FLIRThermalDataset(splits["train"].split_dir, mode="16bit", target_classes=["person", "bike", "car"])
    ds_8 = FLIRThermalDataset(splits["train"].split_dir, mode="8bit_minmax", target_classes=["person", "bike", "car"])

    imgs_16, tgts_16 = detection_collate_fn([ds_16[i] for i in range(len(ds_16))])
    imgs_8, tgts_8 = detection_collate_fn([ds_8[i] for i in range(len(ds_8))])

    hdr_model, _ = build_detector_experiment(
        variant="hdr_irnet",
        num_classes=3,
        backbone_name="fasterrcnn_mobilenet_v3_large_fpn",
        pretrained_backbone=False,
    )
    base_model, _ = build_detector_experiment(
        variant="8bit_minmax",
        num_classes=3,
        backbone_name="fasterrcnn_mobilenet_v3_large_fpn",
        pretrained_backbone=False,
    )

    grad_info = verify_hdr_gradient_flow(hdr_model, imgs_16, tgts_16, torch.device("cpu"))
    assert grad_info["has_hdr_layer"] is True
    assert grad_info["grad_raw_k"] > 0.0
    assert grad_info["grad_b"] > 0.0

    base_model.train()
    base_losses = base_model(imgs_8, tgts_8)
    sum(base_losses.values()).backward()


def test_map_metrics_perfect_match() -> None:
    gt = [{"boxes": np.array([[10.0, 10.0, 50.0, 50.0]]), "labels": np.array([1])}]
    pred = [
        {
            "boxes": np.array([[10.0, 10.0, 50.0, 50.0]]),
            "scores": np.array([0.95]),
            "labels": np.array([1]),
        }
    ]
    res = compute_map_metrics(pred, gt, num_classes=3)
    assert res["mAP@0.5"] == pytest.approx(1.0)
    assert res["mAP@0.5:0.95"] == pytest.approx(1.0)


def test_f1_and_confusion_matrix_with_fp_fn(tmp_path: Path) -> None:
    gt = [
        {
            "boxes": np.array([[10.0, 10.0, 50.0, 50.0], [100.0, 100.0, 140.0, 140.0]]),
            "labels": np.array([1, 2]),
        }
    ]
    pred = [
        {
            "boxes": np.array([[10.0, 10.0, 50.0, 50.0], [200.0, 200.0, 230.0, 230.0]]),
            "scores": np.array([0.90, 0.80]),
            "labels": np.array([1, 1]),
        }
    ]
    cls_res = compute_detection_classification_metrics(
        pred, gt, num_classes=2, class_names=["person", "car"], iou_threshold=0.50, conf_threshold=0.25
    )
    # person: TP=1, FP=1, FN=0 -> P=0.5, R=1.0, F1=2/3
    assert cls_res["per_class"]["person"]["tp"] == 1
    assert cls_res["per_class"]["person"]["fp"] == 1
    assert cls_res["per_class"]["person"]["precision"] == pytest.approx(0.5)
    assert cls_res["per_class"]["person"]["recall"] == pytest.approx(1.0)
    assert cls_res["per_class"]["person"]["f1"] == pytest.approx(2.0 / 3.0, abs=1e-4)
    # car: TP=0, FN=1 (missed)
    assert cls_res["per_class"]["car"]["fn"] == 1
    assert cls_res["confusion_matrix"] == [[1, 0, 0], [0, 0, 1], [1, 0, 0]]

    png_path = tmp_path / "cm.png"
    save_confusion_matrix_plot(cls_res["confusion_matrix"], cls_res["confusion_matrix_labels"], png_path)
    assert png_path.exists() and png_path.stat().st_size > 0


def test_v31_backbone_unfrozen_and_resolution() -> None:
    model, _ = build_detector_experiment(
        variant="hdr_irnet",
        num_classes=8,
        backbone_name="fasterrcnn_resnet50_fpn_v2",
        pretrained_backbone=False,
        trainable_backbone_layers=5,
        min_size=640,
        max_size=800,
    )
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable == total, f"Expected 100% trainable params with trainable_backbone_layers=5, got {trainable}/{total}"
    assert model.detector.backbone.body.conv1.weight.requires_grad is True
    assert tuple(model.detector.transform.min_size) == (640,)
    assert int(model.detector.transform.max_size) == 800


def test_v31_thermal_safe_augmentation(tmp_path: Path) -> None:
    ds_root = generate_synthetic_flir_dataset(
        tmp_path / "FLIR_AUG", num_train=4, num_val=2, height=128, width=160, seed=19
    )
    splits = discover_flir_splits(ds_root)
    ds_aug = FLIRThermalDataset(
        splits["train"].split_dir,
        mode="16bit",
        target_classes=["person", "bike", "car"],
        augment=True,
        hflip_prob=1.0,
        crop_prob=1.0,
        crop_min_scale=0.85,
    )
    img, tgt = ds_aug[0]
    assert img.shape == (1, 128, 160)
    assert float(img.max()) > 255.0  # 14/16-bit DN physics preserved
    boxes = tgt["boxes"]
    assert boxes.shape[0] > 0
    assert bool(((boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])).all())
    assert float(boxes[:, [0, 2]].min()) >= 0.0 and float(boxes[:, [0, 2]].max()) <= 160.0
    assert float(boxes[:, [1, 3]].min()) >= 0.0 and float(boxes[:, [1, 3]].max()) <= 128.0


def test_v31_train_compare_resume_baseline_cache_and_snapshots(tmp_path: Path) -> None:
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import eval_high_dr
    import train_compare

    ds_root = generate_synthetic_flir_dataset(
        tmp_path / "FLIR_V31", num_train=4, num_val=2, height=128, width=160, seed=23
    )
    out1 = tmp_path / "run1"
    cache_dir = tmp_path / "baselines_cache"

    res1 = train_compare.run_comparison(
        dataset_root=ds_root,
        output_dir=out1,
        variants=("8bit_minmax", "hdr_irnet"),
        backbone_name="fasterrcnn_mobilenet_v3_large_fpn",
        pretrained_backbone=False,
        trainable_backbone_layers=5,
        min_size=128,
        max_size=160,
        epochs=2,
        batch_size=2,
        grad_accum=2,
        warmup_epochs=1,
        use_augment=True,
        target_classes=("person", "bike", "car"),
        use_amp=False,
        eval_every_epoch=True,
        baseline_ckpt_dir=cache_dir,
        snapshot_every_epoch=True,
    )
    assert res1["8bit_minmax"]["reused_from_baseline"] is False
    assert (cache_dir / "8bit_minmax_best.pt").exists()
    assert (out1 / "hdr_irnet_resume.pt").exists()
    assert (out1 / "epoch_progress" / "ep01_anchor.png").exists()
    assert (out1 / "epoch_progress" / "ep02_anchor.png").exists()
    assert (out1 / "hdr_vs_8bit_diagnostics.png").exists()
    assert (out1 / "hdr_vs_8bit_gallery.png").exists()

    # Run 2: reuse cached baseline without retraining 8bit_minmax
    out2 = tmp_path / "run2"
    res2 = train_compare.run_comparison(
        dataset_root=ds_root,
        output_dir=out2,
        variants=("8bit_minmax",),
        backbone_name="fasterrcnn_mobilenet_v3_large_fpn",
        pretrained_backbone=False,
        trainable_backbone_layers=5,
        min_size=128,
        max_size=160,
        epochs=1,
        batch_size=2,
        target_classes=("person", "bike", "car"),
        use_amp=False,
        eval_every_epoch=True,
        baseline_ckpt_dir=cache_dir,
    )
    assert res2["8bit_minmax"]["reused_from_baseline"] is True

    # Run 3: resume hdr_irnet from epoch 2 -> epoch 3
    res3 = train_compare.run_comparison(
        dataset_root=ds_root,
        output_dir=out1,
        variants=("hdr_irnet",),
        backbone_name="fasterrcnn_mobilenet_v3_large_fpn",
        pretrained_backbone=False,
        trainable_backbone_layers=5,
        min_size=128,
        max_size=160,
        epochs=3,
        batch_size=2,
        grad_accum=2,
        warmup_epochs=1,
        target_classes=("person", "bike", "car"),
        use_amp=False,
        eval_every_epoch=True,
        resume=True,
        snapshot_every_epoch=True,
    )
    assert len(res3["hdr_irnet"]["epoch_history"]) == 3
    assert (out1 / "epoch_progress" / "ep03_anchor.png").exists()

    # Verify eval_high_dr works cleanly with single variant AND with --baseline-ckpt-dir
    cfg_path = tmp_path / "mini_cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "project": {"seed": 42},
                "data": {"target_classes": ["person", "bike", "car"]},
                "detector": {
                    "backbone": "fasterrcnn_mobilenet_v3_large_fpn",
                    "freeze_backbone": False,
                    "trainable_backbone_layers": 5,
                    "min_size": 128,
                    "max_size": 160,
                },
                "hdr_layer": {"norm_mode": "quantile_dual"},
            }
        ),
        encoding="utf-8",
    )
    eval_high_dr.run_high_dr_eval(
        dataset_root=ds_root,
        ckpt_dir=out1,
        out_dir=out1 / "high_dr_eval_single",
        config_path=cfg_path,
        variants=("hdr_irnet",),
        ckpt_tags=("best",),
        batch_size=2,
    )
    assert (out1 / "high_dr_eval_single" / "high_dr_summary_best.md").exists()
    assert (out1 / "high_dr_eval_single" / "high_dr_comparison_best.png").exists()

    eval_high_dr.run_high_dr_eval(
        dataset_root=ds_root,
        ckpt_dir=out1,
        baseline_ckpt_dir=cache_dir,
        out_dir=out1 / "high_dr_eval_cached",
        config_path=cfg_path,
        variants=("8bit_minmax", "hdr_irnet"),
        ckpt_tags=("best",),
        batch_size=2,
    )
    assert (out1 / "high_dr_eval_cached" / "high_dr_summary_best.md").exists()


def test_hdr_v4_learnable_gamma_cdf_dde_bandpass_gradients() -> None:
    for band_mode in ("bandpass", "hybrid"):
        layer = LearnableHDRLayer(
            num_bands=8,
            norm_mode="gamma_cdf",
            use_dde=True,
            band_mode=band_mode,
            use_scene_adaptive=True,
        )
        x = torch.rand(2, 1, 64, 64) * 14000.0 + 1000.0
        x[0, 0, :3, :3] = 55000.0  # Extreme hotspot
        out = layer(x)
        assert out.shape == (2, 3, 64, 64)
        assert float(out.detach().min()) >= 0.0 and float(out.detach().max()) <= 1.0

        luma = layer.encode_luma(x)
        assert luma.shape == (2, 1, 64, 64)
        assert float(luma.min()) >= 0.0 and float(luma.max()) <= 1.0

        loss = out.mean() + (out[:, 0] - out[:, 1]).pow(2).mean() + 0.01 * layer.regularization_loss()
        loss.backward()
        assert layer.raw_gamma is not None and layer.raw_gamma.grad is not None and layer.raw_gamma.grad.abs().sum().item() > 0.0
        assert layer.raw_detail_gain is not None and layer.raw_detail_gain.grad is not None and layer.raw_detail_gain.grad.abs().sum().item() > 0.0
        assert layer.raw_noise_floor is not None and layer.raw_noise_floor.grad is not None and layer.raw_noise_floor.grad.abs().sum().item() > 0.0
        assert layer.dde_mix is not None and layer.dde_mix.grad is not None and layer.dde_mix.grad.abs().sum().item() > 0.0
        assert layer.raw_k.grad is not None and layer.raw_k.grad.abs().sum().item() > 0.0
        assert layer.b.grad is not None and layer.b.grad.abs().sum().item() > 0.0
        assert layer.proj.weight.grad is not None and layer.proj.weight.grad.abs().sum().item() > 0.0

        params = layer.describe_parameters()
        assert "gamma" in params and "detail_gain" in params and "noise_floor_ratio" in params and "dde_weights" in params


def test_v61_ychroma_gradients_narrow_dr_and_reg_prescaled() -> None:
    from termalhdr.models import LearnableYChromaHDRv61, build_hdr_layer

    layer = build_hdr_layer({"hdr_arch": "y_chroma_v61"})
    assert isinstance(layer, LearnableYChromaHDRv61)
    assert getattr(layer, "reg_loss_is_prescaled", False) is True
    assert sum(p.numel() for p in layer.parameters() if p.requires_grad) == 29

    # Batch with 1 narrow-DR frame and 1 high-DR + hotspot frame
    x_narrow = torch.linspace(22000.0, 22050.0, 64 * 64, dtype=torch.float32).view(1, 1, 64, 64)
    x_high = torch.rand(1, 1, 64, 64) * 3000.0 + 21000.0
    x_high[0, 0, :4, :4] = 42000.0
    x = torch.cat([x_narrow, x_high], dim=0)

    out = layer(x)
    assert out.shape == (2, 3, 64, 64)
    assert torch.isfinite(out).all()
    assert float(out.detach().min()) >= 0.0 and float(out.detach().max()) <= 1.0

    # Live Studio compatibility: forward_with_intermediates & encode_luma
    inter = layer.forward_with_intermediates(x[:1])
    assert inter["z_rgb"].shape == (1, 3, 64, 64)
    assert inter["bands"].shape == (1, 8, 64, 64)
    assert layer.encode_luma(x[:1]).shape == (1, 1, 64, 64)

    # Narrow-DR frame must NOT be stretched all the way across [0, 1] (proves y_sharp bug is fixed)
    narrow_span = float(out[0].detach().max() - out[0].detach().min())
    assert narrow_span < 0.75, f"Expected calm narrow-DR output, got span={narrow_span:.3f}"

    # All 11 learnable parameter tensors must receive nonzero gradients
    loss = out.mean() + (out[:, 0] - out[:, 2]).pow(2).mean() + layer.regularization_loss()
    loss.backward()
    for name, p in layer.named_parameters():
        assert p.grad is not None and p.grad.abs().sum().item() > 0.0, f"Zero grad for {name}"


def test_evaluate_detector_lrp_uses_050_not_025() -> None:
    from termalhdr.eval.metrics import evaluate_detector

    class _DummyDet(torch.nn.Module):
        def forward(self, images):
            # Score 0.35: counted at conf=0.25 (cls_metrics) but MUST be ignored at lrp_conf=0.50
            return [
                {
                    "boxes": torch.tensor([[10.0, 10.0, 40.0, 40.0], [60.0, 60.0, 90.0, 90.0]]),
                    "scores": torch.tensor([0.85, 0.35]),
                    "labels": torch.tensor([1, 1]),
                }
                for _ in images
            ]

    gt = [{"boxes": torch.tensor([[10.0, 10.0, 40.0, 40.0]]), "labels": torch.tensor([1])}]
    loader = [([torch.zeros(3, 100, 100)], gt)]
    m = evaluate_detector(_DummyDet(), loader, torch.device("cpu"), num_classes=1, class_names=["person"])
    assert m["lrp_fixed_conf"] == 0.5
    assert m["FP@0.50"] == 0  # The 0.35-score FP must NOT leak into FP@0.50!
    assert m["per_class"]["person"]["fp"] == 1  # Still counted in conf=0.25 classification metrics


def test_sequence_disjoint_split_and_cluster_bootstrap() -> None:
    import eval_literature_final
    import train_compare

    id_to_fn = {}
    common_ids = []
    iid = 1
    for seq_i in range(20):
        for frame_i in range(10):
            id_to_fn[iid] = f"data/video-SEQ{seq_i:02d}-frame-{frame_i:06d}-abc.jpg"
            common_ids.append(iid)
            iid += 1

    tr_ids, va_ids, tr_seqs, va_seqs = train_compare.split_ids_by_sequence(
        id_to_fn, common_ids, val_ratio=0.15, seed=42
    )
    assert len(set(tr_seqs) & set(va_seqs)) == 0
    assert len(set(tr_ids) & set(va_ids)) == 0
    assert len(tr_ids) + len(va_ids) == len(common_ids)

    # Sequence-clustered paired bootstrap
    ca = np.array([[5, 1, 2, 0.2]] * 10 + [[4, 2, 1, 0.3]] * 10, dtype=np.float64)
    cb = np.array([[4, 3, 3, 0.4]] * 10 + [[3, 4, 2, 0.5]] * 10, dtype=np.float64)
    clusters = ["video-A"] * 10 + ["video-B"] * 10
    res = eval_literature_final.run_paired_bootstrap(ca, cb, n_boot=200, seed=42, cluster_ids=clusters)
    assert res["bootstrap_unit"] == "sequence"
    assert res["n_clusters"] == 2
    assert res["n_frames"] == 20

