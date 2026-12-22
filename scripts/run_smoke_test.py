"""End-to-end smoke test: 8-bit Baseline vs HDR-IRNet (real FLIR if present, else synthetic 14-bit)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from termalhdr.data import discover_flir_splits, generate_synthetic_flir_dataset
from train_compare import run_comparison


def main() -> int:
    parser = argparse.ArgumentParser(description="TermalHDR end-to-end smoke test")
    parser.add_argument("--flir-root", type=Path, default=Path("data/FLIR_ADAS_v2"))
    parser.add_argument("--synthetic-root", type=Path, default=Path("data/synthetic_flir_smoke"))
    parser.add_argument("--out", type=Path, default=Path("outputs/smoke_test"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-train", type=int, default=24)
    parser.add_argument("--num-val", type=int, default=8)
    parser.add_argument("--pretrained", action="store_true", help="İndirilmiş/önbellekli torchvision backbone kullan")
    args = parser.parse_args()

    use_real = False
    if args.flir_root.exists():
        splits = discover_flir_splits(args.flir_root)
        if "train" in splits and "val" in splits and splits["train"].tiff_dir is not None:
            use_real = True

    if use_real:
        print(f"Gerçek FLIR ADAS v2 (14/16-bit TIFF) bulundu: {args.flir_root}")
        dataset_root = args.flir_root
        max_train, max_val = args.num_train, args.num_val
        target_classes = ["person", "bike", "car"]
    else:
        print(f"Gerçek FLIR ADAS v2 bulunamadı; 14-bit sentetik smoke-test verisi üretiliyor: {args.synthetic_root}")
        dataset_root = generate_synthetic_flir_dataset(
            args.synthetic_root,
            num_train=args.num_train,
            num_val=args.num_val,
        )
        max_train, max_val = None, None
        target_classes = ["person", "bike", "car"]

    run_comparison(
        dataset_root=dataset_root,
        output_dir=args.out,
        variants=("8bit_minmax", "hdr_irnet"),
        backbone_name="fasterrcnn_mobilenet_v3_large_fpn",
        pretrained_backbone=args.pretrained,
        freeze_backbone=False,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_train=max_train,
        max_val=max_val,
        target_classes=target_classes,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
