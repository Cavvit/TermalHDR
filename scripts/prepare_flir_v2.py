"""FLIR Thermal ADAS v2 (14/16-bit TIFF) dataset preparation, verification & YOLO export."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from termalhdr.data import discover_flir_splits, export_flir_to_yolo, read_raw_thermal


def download_via_kaggle(dataset_slug: str, dest_dir: Path) -> None:
    """Download and unzip FLIR ADAS v2 via Kaggle CLI (requires ~/.kaggle/kaggle.json)."""
    if shutil.which("kaggle") is None:
        raise RuntimeError(
            "kaggle CLI bulunamadı. Kurmak için: uv pip install kaggle "
            "ve ~/.kaggle/kaggle.json API anahtarını ekleyin."
        )
    dest_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        dataset_slug,
        "-p",
        str(dest_dir),
        "--unzip",
    ]
    print("Çalıştırılıyor:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def extract_zip_archive(zip_path: Path, dest_dir: Path) -> None:
    if not zip_path.exists():
        raise FileNotFoundError(f"Zip arşivi bulunamadı: {zip_path}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"Arşiv açılıyor: {zip_path} -> {dest_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)


def verify_flir_dataset(dataset_root: Path, sample_limit: int = 10, export_yolo: bool = False) -> int:
    splits = discover_flir_splits(dataset_root)
    if not splits:
        print(f"[HATA] {dataset_root} altında FLIR split klasörü bulunamadı.")
        print("Beklenen yapı: FLIR_ADAS_v2/{images_thermal_train, images_thermal_val}/coco.json + analyticsData/*.tiff")
        return 1

    print(f"Veri seti kökü doğrulandı: {dataset_root}")
    for key, sp in splits.items():
        print(f"\n--- Split: {key} ({sp.split_dir}) ---")
        print(f"  COCO JSON : {sp.coco_json} (var={sp.coco_json.exists()})")
        print(f"  16-bit Dir: {sp.tiff_dir}")
        print(f"  8-bit Dir : {sp.jpg_dir}")

        if sp.tiff_dir is not None:
            tiffs = sorted(list(sp.tiff_dir.glob("*.tiff")) + list(sp.tiff_dir.glob("*.tif")))
            print(f"  TIFF sayısı: {len(tiffs)}")
            for p in tiffs[:sample_limit]:
                _, info = read_raw_thermal(p, require_high_bit=True, return_info=True)
                print(
                    f"    {p.name}: dtype={info.dtype}, shape={info.shape}, "
                    f"DN=[{info.min_dn:.0f}, {info.max_dn:.0f}], span={info.dynamic_range:.0f}, "
                    f"~{info.inferred_bits}-bit"
                )
        else:
            print("  [UYARI] 14/16-bit TIFF klasörü bulunamadı! Yalnızca 8-bit JPEG varsa HDR-IRNet eğitilemez.")

        if export_yolo and sp.coco_json.exists():
            yolo_out = sp.split_dir / "yolo_labels"
            stats = export_flir_to_yolo(sp.split_dir, yolo_out, coco_json=sp.coco_json)
            print(f"  YOLO export tamamlandı -> {yolo_out}: {stats}")

    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="FLIR Thermal ADAS v2 (14/16-bit) veri hazırlığı")
    parser.add_argument("--root", type=Path, default=Path("data/FLIR_ADAS_v2"), help="Hedef FLIR_ADAS_v2 kökü")
    parser.add_argument("--kaggle", action="store_true", help="Kaggle CLI ile samdazel/teledyne-flir-adas-thermal-dataset-v2 indir")
    parser.add_argument("--slug", default="samdazel/teledyne-flir-adas-thermal-dataset-v2")
    parser.add_argument("--zip", type=Path, default=None, help="Teledyne FLIR portalından indirilen .zip dosyası")
    parser.add_argument("--export-yolo", action="store_true", help="COCO JSON etiketlerini YOLO .txt formatına dönüştür")
    parser.add_argument("--samples", type=int, default=5, help="İncelenecek örnek TIFF sayısı")
    args = parser.parse_args(argv)

    if args.kaggle:
        download_via_kaggle(args.slug, args.root)
    if args.zip is not None:
        extract_zip_archive(args.zip, args.root)

    return verify_flir_dataset(args.root, sample_limit=args.samples, export_yolo=args.export_yolo)


if __name__ == "__main__":
    raise SystemExit(main())
