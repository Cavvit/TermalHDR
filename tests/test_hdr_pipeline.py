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


def test_lrp_total_gt_zero_counts_false_positives_in_micro_and_vru() -> None:
    import eval_literature_final
    from termalhdr.eval.metrics import compute_lrp_metrics as pkg_compute_lrp

    # person (id=1, VRU): 1 GT + 1 perfect TP (0.90)
    # motor  (id=2, VRU): 0 GT + 1 FP >= 0.50 (0.80) + 1 sub-threshold pred (0.30)
    # truck  (id=3, non-VRU): 0 GT + 1 FP >= 0.50 (0.75)
    gts = [{"boxes": np.array([[10.0, 10.0, 50.0, 50.0]], dtype=np.float32), "labels": np.array([1], dtype=np.int64)}]
    preds = [
        {
            "boxes": np.array(
                [
                    [10.0, 10.0, 50.0, 50.0],
                    [60.0, 60.0, 90.0, 90.0],
                    [20.0, 60.0, 45.0, 90.0],
                    [100.0, 100.0, 150.0, 150.0],
                ],
                dtype=np.float32,
            ),
            "scores": np.array([0.90, 0.80, 0.30, 0.75], dtype=np.float32),
            "labels": np.array([1, 2, 2, 3], dtype=np.int64),
        }
    ]
    class_names = ["person", "motor", "truck"]

    m_pkg = pkg_compute_lrp(preds, gts, class_names, iou_threshold=0.50, fixed_conf=0.50)
    m_lit = eval_literature_final.compute_lrp_metrics(preds, gts, class_names, iou_threshold=0.50, fixed_conf=0.50)
    pf_counts = eval_literature_final._per_frame_lrp_counts({0: preds[0]}, {0: gts[0]}, [0], None, 0.50, 0.50)

    # Micro at conf>=0.50: TP=1 (person), FP=2 (motor@0.80 + truck@0.75), FN=0, loc=0 -> uLRP = 2/3, Score = 33.333
    assert m_pkg["FP@0.50"] == 2
    assert m_lit["FP@0.50"] == 2
    assert int(pf_counts[0, 0]) == 1 and int(pf_counts[0, 1]) == 2 and int(pf_counts[0, 2]) == 0
    assert m_pkg["uLRP_Score@0.50"] == pytest.approx(100.0 * (1.0 - 2.0 / 3.0), abs=1e-2)
    assert m_lit["uLRP_Score@0.50"] == pytest.approx(m_pkg["uLRP_Score@0.50"], abs=1e-3)
    # VRU micro at conf>=0.50: TP=1 (person), FP=1 (motor@0.80; truck excluded) -> vru_uLRP = 1/2, Score = 50.0
    assert m_pkg["vru_uLRP_Score@0.50"] == pytest.approx(50.0, abs=1e-3)
    # Macro moLRP excludes absent GT classes -> person oLRP = 0.0 -> moLRP_Score = 100.0
    assert m_pkg["moLRP_Score"] == pytest.approx(100.0, abs=1e-3)
    assert m_lit["moLRP_Score"] == pytest.approx(100.0, abs=1e-3)


def test_overlapping_two_gt_two_pred_coco_masked_matching_all_evaluators() -> None:
    import eval_literature_final
    from termalhdr.eval.metrics import compute_lrp_metrics as pkg_compute_lrp

    # Two overlapping GTs of class 1:
    # Pred0 (0.95) matches GT0 (IoU=1.0).
    # Pred1 (0.85) has higher IoU with already-matched GT0 (95/105=0.9048) than unmatched GT1 (85/115=0.7391 >= 0.50).
    # Under COCO masked matching (~matched), Pred1 MUST match GT1 as TP (not fail on GT0 as FP!).
    gts = [
        {
            "boxes": np.array([[0.0, 0.0, 100.0, 100.0], [20.0, 0.0, 120.0, 100.0]], dtype=np.float32),
            "labels": np.array([1, 1], dtype=np.int64),
        }
    ]
    preds = [
        {
            "boxes": np.array([[0.0, 0.0, 100.0, 100.0], [5.0, 0.0, 105.0, 100.0]], dtype=np.float32),
            "scores": np.array([0.95, 0.85], dtype=np.float32),
            "labels": np.array([1, 1], dtype=np.int64),
        }
    ]

    map_res = compute_map_metrics(preds, gts, num_classes=1)
    assert map_res["mAP@0.5"] == pytest.approx(1.0)

    lrp_pkg = pkg_compute_lrp(preds, gts, ["person"], iou_threshold=0.50, fixed_conf=0.50)
    lrp_lit = eval_literature_final.compute_lrp_metrics(preds, gts, ["person"], iou_threshold=0.50, fixed_conf=0.50)
    assert lrp_pkg["FP@0.50"] == 0
    assert lrp_lit["TP@0.50"] == 2 and lrp_lit["FP@0.50"] == 0 and lrp_lit["FN@0.50"] == 0
    assert lrp_pkg["uLRP_Score@0.50"] == pytest.approx(lrp_lit["uLRP_Score@0.50"], abs=1e-3)

    lamr_res = eval_literature_final.compute_lamr_fppi(preds, gts, [1], iou_threshold=0.50)
    assert lamr_res["LAMR_pct"] == pytest.approx(0.0, abs=1e-3)

    scale_res = eval_literature_final.compute_coco_scale_ap(preds, gts, num_classes=1, iou_threshold=0.50)
    assert scale_res["AP50_L"] == pytest.approx(100.0, abs=1e-3)

    tide_res = eval_literature_final.compute_tide_metrics(preds, gts, num_classes=1, tau_f=0.50, fixed_conf=0.50)
    assert tide_res["base_mAP50_pct"] == pytest.approx(100.0, abs=1e-3)
    assert tide_res["tide_lite_050"]["TP"] == 2 and tide_res["tide_lite_050"]["DUP"] == 0

    pf = eval_literature_final._per_frame_lrp_counts({0: preds[0]}, {0: gts[0]}, [0], [1], 0.50, 0.50)
    assert int(pf[0, 0]) == 2 and int(pf[0, 1]) == 0 and int(pf[0, 2]) == 0


def test_skip_empty_false_and_bootstrap_single_cluster_guard_and_sign_flip(tmp_path: Path) -> None:
    import json
    import eval_high_dr
    import eval_literature_final

    ds_root = generate_synthetic_flir_dataset(
        tmp_path / "FLIR_EMPTY", num_train=2, num_val=3, height=64, width=80, seed=31
    )
    splits = discover_flir_splits(ds_root)
    val_coco_path = splits["val"].coco_json
    coco = json.loads(val_coco_path.read_text(encoding="utf-8"))
    empty_img_id = int(coco["images"][-1]["id"])
    coco["annotations"] = [a for a in coco["annotations"] if int(a["image_id"]) != empty_img_id]
    val_coco_path.write_text(json.dumps(coco), encoding="utf-8")

    ds_skip = FLIRThermalDataset(splits["val"].split_dir, mode="16bit", skip_empty=True)
    ds_keep = FLIRThermalDataset(splits["val"].split_dir, mode="16bit", skip_empty=False)
    assert len(ds_skip) == 2 and ds_skip.num_empty_frames == 0
    assert len(ds_keep) == 3 and ds_keep.num_empty_frames == 1

    # Verify empty sample yields valid (0, 4) boxes tensor
    empty_idx = next(i for i, s in enumerate(ds_keep.samples) if int(s["image_id"]) == empty_img_id)
    _, tgt_empty = ds_keep[empty_idx]
    assert tgt_empty["boxes"].shape == (0, 4) and tgt_empty["labels"].shape == (0,)

    # Evaluation helper _build_aligned_val_datasets defaults to skip_empty=False
    val_ds_map, val_samples_map, _ = eval_high_dr._build_aligned_val_datasets(
        splits, ["hdr_irnet"], ["person", "bike", "car"], seed=42, eval_split="val"
    )
    assert len(val_ds_map["hdr_irnet"]) == 3
    assert sum(1 for s in val_samples_map["hdr_irnet"] if len(s["objects"]) == 0) == 1

    # <2 clusters in bootstrap must warn and NEVER silently fall back to "frame"
    ca = np.array([[4, 1, 1, 0.2]] * 8, dtype=np.float64)
    cb = np.array([[2, 3, 3, 0.5]] * 8, dtype=np.float64)
    with pytest.warns(RuntimeWarning, match="contains only 1 unique cluster"):
        b_res = eval_literature_final.run_paired_bootstrap(
            ca, cb, n_boot=100, seed=42, cluster_ids=["video-ONLY"] * 8, cluster_unit_name="sequence"
        )
    assert b_res["insufficient_clusters"] is True
    assert b_res["bootstrap_unit"] != "frame"
    assert b_res["d_uLRP_Score_050"]["ci95_lo"] is None
    assert b_res["d_uLRP_Score_050"]["p_value"] is None

    # Time-blocked cluster builder & exact 8-video sign-flip
    fake_samples = [
        {"image_id": v * 1000 + f, "file_name": f"data/video-V{v:02d}-frame-{f:06d}-x.jpg"}
        for v in range(8)
        for f in range(260)
    ]
    blk_map = eval_literature_final.build_time_block_ids(fake_samples, block_size=125)
    assert len(blk_map) == 8 * 260
    assert len(set(blk_map.values())) == 16  # 260 = 125 + 135 (20-frame tail merged cleanly) -> 2 blocks/video * 8

    sf = eval_literature_final.compute_exact_video_sign_flip([1.5, 0.8, 2.1, 0.4, 1.1, 0.9, 1.7, 0.6])
    assert sf["exact"] is True and sf["wins_a"] == 8 and sf["n_videos"] == 8
    assert sf["p_value"] == pytest.approx(2.0 / 256.0, abs=1e-5)


def test_pycocotools_cross_check_if_available() -> None:
    pytest.importorskip("pycocotools")
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gts = [
        {
            "boxes": np.array([[10.0, 10.0, 90.0, 90.0], [25.0, 10.0, 105.0, 90.0]], dtype=np.float32),
            "labels": np.array([1, 1], dtype=np.int64),
        },
        {
            "boxes": np.array([[40.0, 40.0, 120.0, 140.0]], dtype=np.float32),
            "labels": np.array([2], dtype=np.int64),
        },
    ]
    preds = [
        {
            "boxes": np.array([[10.0, 10.0, 90.0, 90.0], [15.0, 10.0, 95.0, 90.0], [200.0, 200.0, 240.0, 240.0]], dtype=np.float32),
            "scores": np.array([0.96, 0.84, 0.55], dtype=np.float32),
            "labels": np.array([1, 1, 1], dtype=np.int64),
        },
        {
            "boxes": np.array([[42.0, 41.0, 118.0, 139.0]], dtype=np.float32),
            "scores": np.array([0.91], dtype=np.float32),
            "labels": np.array([2], dtype=np.int64),
        },
    ]
    ours = compute_map_metrics(preds, gts, num_classes=2)

    coco_gt = COCO()
    anns = []
    aid = 1
    for img_idx, g in enumerate(gts, start=1):
        for b, l in zip(g["boxes"], g["labels"]):
            w, h = float(b[2] - b[0]), float(b[3] - b[1])
            anns.append(
                {
                    "id": aid,
                    "image_id": img_idx,
                    "category_id": int(l),
                    "bbox": [float(b[0]), float(b[1]), w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
            aid += 1
    coco_gt.dataset = {
        "images": [{"id": 1, "width": 640, "height": 512}, {"id": 2, "width": 640, "height": 512}],
        "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "car"}],
        "annotations": anns,
    }
    coco_gt.createIndex()

    dt_list = []
    for img_idx, p in enumerate(preds, start=1):
        for b, sc, l in zip(p["boxes"], p["scores"], p["labels"]):
            dt_list.append(
                {
                    "image_id": img_idx,
                    "category_id": int(l),
                    "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                    "score": float(sc),
                }
            )
    coco_dt = coco_gt.loadRes(dt_list)
    ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    assert ours["mAP@0.5:0.95"] == pytest.approx(float(ev.stats[0]), abs=1e-4)
    assert ours["mAP@0.5"] == pytest.approx(float(ev.stats[1]), abs=1e-4)


def test_eval_literature_final_per_video_lovo_figures_and_official_strict_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    import eval_literature_final

    # 1) Official registry MUST raise FileNotFoundError (never silently skip missing checkpoints)
    proc = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "scripts" / "eval_literature_final.py"),
            "--drive-out",
            str(tmp_path / "empty_drive"),
            "--registry",
            "official",
            "--out-dir",
            str(tmp_path / "out_missing"),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "FileNotFoundError" in (proc.stderr + proc.stdout)

    # 2) Exercise per_video_summary.csv, LOVO, exact sign-flip, slice video dist, and fig1..fig5 with Phase-2 keys
    specs = [
        eval_literature_final.ModelSpec(
            key="8bit_jpg_1_ep50",
            label="8-bit JPG Official (Ep50 Last)",
            variant="8bit_jpg",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="baselines_1_official_50ep/8bit_jpg_last.pt",
            drive_cache_rel=None,
            color="#334155",
        ),
        eval_literature_final.ModelSpec(
            key="v6_1_ep50",
            label="HDR-IRNet v6.1 Y-ChromaFast (Ep50 Last, 29p)",
            variant="hdr_irnet",
            config_rel="configs/v61_ychroma_resnet50.yaml",
            ckpt_rel="run_v6_1_official_50ep/hdr_irnet_last.pt",
            drive_cache_rel=None,
            color="#047857",
        ),
    ]
    class_names = ["person", "car"]
    id_to_seq = {}
    gts_ref = {}
    preds_all = {"8bit_jpg_1_ep50": {}, "v6_1_ep50": {}}
    dr_rows = []
    for v_idx in range(4):
        for f_idx in range(5):
            iid = v_idx * 10 + f_idx + 1
            fn = f"data/video-TST{v_idx:02d}-frame-{f_idx:06d}-z.jpg"
            id_to_seq[iid] = f"video-TST{v_idx:02d}"
            dr_rows.append(
                {
                    "val_pos": len(dr_rows),
                    "image_id": iid,
                    "file_name": fn,
                    "dr_full": float(1000 + 400 * v_idx + 50 * f_idx),
                    "dr_bits": 11.0,
                    "dr_robust": float(800 + 350 * v_idx + 40 * f_idx),
                    "hotspot_ratio": float(0.05 * (v_idx + 1) + 0.01 * f_idx),
                    "num_gt_boxes": 0 if f_idx == 4 else 1,
                }
            )
            if f_idx == 4:
                gts_ref[iid] = {
                    "boxes": np.zeros((0, 4), dtype=np.float32),
                    "labels": np.zeros((0,), dtype=np.int64),
                }
            else:
                gts_ref[iid] = {
                    "boxes": np.array([[10.0, 10.0, 70.0, 90.0]], dtype=np.float32),
                    "labels": np.array([1], dtype=np.int64),
                }
            # v6_1_ep50: clean TP on non-empty, 0 FP on empty; 8bit_jpg_1_ep50: extra FP on empty frames
            preds_all["v6_1_ep50"][iid] = (
                {
                    "boxes": np.zeros((0, 4), dtype=np.float32),
                    "scores": np.zeros((0,), dtype=np.float32),
                    "labels": np.zeros((0,), dtype=np.int64),
                }
                if f_idx == 4
                else {
                    "boxes": np.array([[10.0, 10.0, 70.0, 90.0]], dtype=np.float32),
                    "scores": np.array([0.92], dtype=np.float32),
                    "labels": np.array([1], dtype=np.int64),
                }
            )
            preds_all["8bit_jpg_1_ep50"][iid] = {
                "boxes": np.array([[12.0, 12.0, 68.0, 88.0], [150.0, 150.0, 200.0, 200.0]], dtype=np.float32),
                "scores": np.array([0.85, 0.72], dtype=np.float32),
                "labels": np.array([1, 2], dtype=np.int64),
            }

    from eval_high_dr import build_dr_slices

    slices, cutoffs = build_dr_slices(dr_rows)
    sv_dist = eval_literature_final.compute_slice_video_distribution(slices, id_to_seq)
    assert sv_dist["all_val"]["total_frames"] == 20 and sv_dist["all_val"]["n_videos_present"] == 4

    pv_rows, va = eval_literature_final.compute_per_video_and_lovo_analysis(
        preds_all, gts_ref, id_to_seq, specs, class_names, [("v6_1_ep50", "8bit_jpg_1_ep50")]
    )
    assert len(pv_rows) == 4 * 2
    assert va["pairwise"]["v6_1_ep50_vs_8bit_jpg_1_ep50"]["sign_flip"]["uLRP_Score_050"]["wins_a"] == 4
    assert va["pairwise"]["v6_1_ep50_vs_8bit_jpg_1_ep50"]["lovo"]["uLRP_Score_050"]["folds_a_ahead"] == 4

    # Build minimal results structure and verify CSV/MD + all 5 figures render without hardcoded 1,465 errors
    results = {
        "meta": {
            "eval_split": "test",
            "split_display": "Test",
            "skip_empty": False,
            "n_eval_frames": 20,
            "n_empty_frames": 4,
            "n_sequences": 4,
            "boot_iters": 50,
            "primary_bootstrap_unit": "sequence",
            "time_block_size": 10,
        },
        "slice_video_distribution": sv_dist,
        "slices": {},
        "bootstrap": {"v6_1_ep50_vs_8bit_jpg_1_ep50": {}},
        "bootstrap_time_block": {"v6_1_ep50_vs_8bit_jpg_1_ep50": {}},
        "per_video_rows": pv_rows,
        "video_analysis": va,
    }
    for sl in eval_literature_final.SLICE_ORDER:
        oids = sorted(slices[sl])
        results["slices"][sl] = {}
        for sp in specs:
            ps = [preds_all[sp.key][i] for i in oids]
            gs = [gts_ref[i] for i in oids]
            results["slices"][sl][sp.key] = {
                "all_8": {
                    "frames": len(oids),
                    "coco": compute_map_metrics(ps, gs, 2),
                    "cls_025": compute_detection_classification_metrics(ps, gs, 2, class_names=class_names, conf_threshold=0.25),
                    "cls_050": compute_detection_classification_metrics(ps, gs, 2, class_names=class_names, conf_threshold=0.50),
                    "lrp": eval_literature_final.compute_lrp_metrics(ps, gs, class_names),
                    "tide": eval_literature_final.compute_tide_metrics(ps, gs, 2),
                    "coco_scale": eval_literature_final.compute_coco_scale_ap(ps, gs, 2),
                },
                "main_6": {
                    "coco": compute_map_metrics(ps, gs, 2),
                    "lrp": eval_literature_final.compute_lrp_metrics(ps, gs, class_names),
                },
                "vru_3": {
                    "coco": compute_map_metrics(ps, gs, 2),
                    "lrp": eval_literature_final.compute_lrp_metrics(ps, gs, class_names),
                },
                "adas_lamr": {
                    "person": eval_literature_final.compute_lamr_fppi(ps, gs, [1]),
                    "vru": eval_literature_final.compute_lamr_fppi(ps, gs, [1]),
                },
            }
    for sl in ("all_val", "robust_hdr_top20", "high_dr_top20", "hotspot_top10"):
        oids = sorted(slices[sl])
        ca = eval_literature_final._per_frame_lrp_counts(preds_all["v6_1_ep50"], gts_ref, oids, None)
        cb = eval_literature_final._per_frame_lrp_counts(preds_all["8bit_jpg_1_ep50"], gts_ref, oids, None)
        seqs = [id_to_seq[i] for i in oids]
        b_entry = eval_literature_final.run_paired_bootstrap(ca, cb, n_boot=50, cluster_ids=seqs)
        results["bootstrap"]["v6_1_ep50_vs_8bit_jpg_1_ep50"][sl] = {"all_8": b_entry, "vru_3": b_entry}
        results["bootstrap_time_block"]["v6_1_ep50_vs_8bit_jpg_1_ep50"][sl] = {"all_8": b_entry, "vru_3": b_entry}

    out_eval = tmp_path / "lit_out"
    out_eval.mkdir(parents=True, exist_ok=True)
    eval_literature_final.write_summary_outputs(results, specs, out_eval)
    eval_literature_final.save_fig1_lrp_vru(results, specs, out_eval / "fig1.png")
    eval_literature_final.save_fig2_tide(results, specs, out_eval / "fig2.png")
    eval_literature_final.save_fig3_vru_fppi(results, specs, out_eval / "fig3.png")
    eval_literature_final.save_fig4_bootstrap(results, out_eval / "fig4.png")
    eval_literature_final.save_fig5_coco_scale(results, specs, out_eval / "fig5.png")

    assert (out_eval / "per_video_summary.csv").exists()
    md_text = (out_eval / "final_literature_summary.md").read_text(encoding="utf-8")
    assert "1,465" not in md_text
    assert "TIDE-benzeri" in md_text and "FLIR-uyarlı MR⁻²" in md_text
    for i in range(1, 6):
        assert (out_eval / f"fig{i}.png").exists() and (out_eval / f"fig{i}.png").stat().st_size > 0


def test_lamr_zero_gt_returns_none_and_paired_cluster_permutation_p_value() -> None:
    import eval_literature_final

    # 1) Zero person GT -> LAMR_pct must be None (undefined, not 0.0% perfect miss rate)
    empty_gts = [{"boxes": np.zeros((0, 4), dtype=np.float32), "labels": np.zeros((0,), dtype=np.int64)}]
    preds = [
        {
            "boxes": np.array([[10.0, 10.0, 40.0, 40.0]], dtype=np.float32),
            "scores": np.array([0.85], dtype=np.float32),
            "labels": np.array([1], dtype=np.int64),
        }
    ]
    lamr_zero = eval_literature_final.compute_lamr_fppi(preds, empty_gts, [1], iou_threshold=0.50)
    assert lamr_zero["LAMR_pct"] is None
    assert lamr_zero["total_gt"] == 0
    assert lamr_zero["status"] == "no_ground_truth"

    # 2) Paired cluster permutation p-value with n=8 videos (exact 2^8 = 256 permutations)
    # Every video has model A strictly better than model B -> exact two-sided p = 2/256 = 0.0078125 -> 0.0078
    ca = np.array([[10, 1, 1, 0.2]] * 8, dtype=np.float64)
    cb = np.array([[7, 4, 4, 0.5]] * 8, dtype=np.float64)
    vids = [f"vid_{i}" for i in range(8)]
    res = eval_literature_final.run_paired_bootstrap(ca, cb, n_boot=500, seed=42, cluster_ids=vids)
    assert res["p_method"] == "exact_cluster_permutation"
    assert res["d_uLRP_Score_050"]["p_value"] == pytest.approx(round(2.0 / 256.0, 4), abs=1e-4)
    assert res["d_uLRP_Score_050"]["ci95_lo"] > 0.0

    # Identical models -> exact p = 1.0
    res_same = eval_literature_final.run_paired_bootstrap(ca, ca.copy(), n_boot=200, seed=42, cluster_ids=vids)
    assert res_same["d_uLRP_Score_050"]["p_value"] == pytest.approx(1.0, abs=1e-4)
    assert res_same["d_uLRP_Score_050"]["diff"] == pytest.approx(0.0, abs=1e-6)




