"""使用第四轮锁定的整图和切片权重预测单张图片。"""
import argparse
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("YOLO_OFFLINE", "true")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image
from citrus.common import ROOT, digest, read_json, write_json
from citrus.experiment import fusion_version_matches, yaml_file
from citrus.fusion import fuse, sliced
from citrus.inference import Detector, draw_prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--group", choices=("m", "control", "p2"), default="m")
    parser.add_argument("--device", default="cpu", help="cpu or GPU index")
    parser.add_argument("--folder", type=Path, help="Downloaded or cloud fourth-round result directory")
    parser.add_argument("--output", type=Path, help="New output directory")
    args = parser.parse_args()
    run = yaml_file("config/round4.yaml")["run"]
    root = args.folder or ROOT/"runs/downloads"/run
    plan = read_json(root/"plan.json")
    lock = read_json(root/(args.group+"_fused")/"val/threshold.json")
    sig = lock["signature"]
    config = sig["fusion_config"]
    if not (lock["calibrated_on"] == "val" and sig["plan"] == digest(root/"plan.json")
            and fusion_version_matches(plan["fusion_sha256"], digest(ROOT/"citrus/fusion.py"))
            and config == plan["config"]["fusion"] and sig["tile_weight"] == read_json(root/"selection.json")["tile_weight"]):
        raise ValueError("Fusion settings or validation lock changed")

    def detector(g, key):
        weights = root/g/"train/weights/best.pt"
        if not weights.exists() and g in ("m", "tile"):
            weights = root.parent/plan["config"]["source"]/g/"train/weights/best.pt"
        if digest(weights) != sig[key]:
            raise ValueError(f"Wrong weights for {g}")
        return Detector(weights, config["imgsz"], args.device, config["candidate_confidence"],
                        config["nms_iou"], config["max_det"])

    with Image.open(args.image) as f:
        image = f.convert("RGB")
    full = detector(args.group, "model").predict(image)
    tiles = sliced(detector("tile", "tile"), image, config)
    boxes = fuse(full, tiles, sig["tile_weight"], config)
    rendered, counts = draw_prediction(image, boxes, lock["confidence"])
    dest = args.output or ROOT/"runs/predictions"/f"{args.image.stem}_{time.time_ns()}"
    dest.mkdir(parents=True, exist_ok=False)
    rendered.save(dest/"detections.jpg", quality=95)
    write_json(dest/"detections.json", dict(image=str(args.image), group=args.group,
               confidence=lock["confidence"], counts=counts, tile_weight=sig["tile_weight"],
               predictions=[b for b in boxes if b[1] >= lock["confidence"]]))
    print(dest, counts)


if __name__ == "__main__":
    main()
