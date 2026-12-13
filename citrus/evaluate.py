"""用验证集校准置信度阈值，再独立评估。"""
from __future__ import annotations

import time
from pathlib import Path

from PIL import Image

from .common import dataset_root, digest, label_path, path, read_json, read_labels, split_images, write_json
from .inference import Detector, draw_prediction
from .metrics import confidence_curves, save_report


def comparison(image, predictions, confidence):
    rendered, _ = draw_prediction(image, predictions, confidence)
    original = image.convert("RGB")
    original.thumbnail((800, 1000))
    rendered.thumbnail((800, 1000))
    canvas = Image.new("RGB", (original.width + rendered.width, max(original.height, rendered.height)), "white")
    canvas.paste(original, (0, 0))
    canvas.paste(rendered, (original.width, 0))
    return canvas


def evaluate(weights, data_file, output, split="val", calibrate=False, threshold_file=None,
             mode="full", grid=3, overlap=.2, imgsz=640, device="cpu", previews=6, progress=None,
             nms_iou=.5, candidate_confidence=.001, max_det=1000):
    weights, output = path(weights), path(output)
    root = dataset_root(data_file)
    manifest = read_json(root / "manifest.json")
    if calibrate and split != "val":
        raise ValueError("Confidence calibration is allowed only on validation")
    if split == "test" and not threshold_file:
        raise ValueError("Test evaluation requires --threshold-file from validation calibration")
    if output.exists():
        raise FileExistsError(f"Use a new evaluation output directory: {output}")
    if mode == "sliding" and manifest["unit"] != "original_image":
        raise ValueError("Sliding inference must evaluate original-image annotations")
    signature = dict(weights_sha256=digest(weights), manifest_sha256=digest(root / "manifest.json"),
                     unit=manifest["unit"], mode=mode, grid=grid if mode == "sliding" else None,
                     overlap=overlap if mode == "sliding" else None, imgsz=imgsz,
                     nms_iou=nms_iou, candidate_confidence=candidate_confidence, max_det=max_det)
    confidence = .25
    if threshold_file:
        saved = read_json(path(threshold_file))
        if saved["signature"] != signature or saved["calibrated_on"] != "val":
            raise ValueError("Threshold file does not match these weights/data/inference settings")
        confidence = float(saved["confidence"])
    detector = Detector(weights, imgsz, device, candidate_confidence, nms_iou, max_det)
    files = split_images(data_file, split)
    records, timings = [], []
    for i, filename in enumerate(files):
        with Image.open(filename) as image:
            targets = read_labels(label_path(filename), *image.size)
            started = time.perf_counter()
            predictions = detector.predict(image, mode, grid, overlap)
            timings.append(time.perf_counter()-started)
            records.append(dict(image=str(filename), width=image.width, height=image.height,
                                targets=targets, predictions=predictions))
            if progress and (i == 0 or (i+1) % 20 == 0 or i+1 == len(files)):
                preview = comparison(image, predictions, confidence) if split == "test" else None
                progress(i+1, len(files), filename.name, preview)
        if (i+1) % 20 == 0:
            print(f"Evaluated {i+1}/{len(files)} images", flush=True)
    if calibrate:
        confidence = confidence_curves(records)["best"]
        write_json(output / "threshold.json", dict(confidence=confidence, calibrated_on="val", signature=signature))
    metadata = dict(**signature, split=split, images=len(files), locked_confidence=confidence,
                    fps=len(timings)/sum(timings),
                    steady_fps=(len(timings)-1)/sum(timings[1:]) if len(timings) > 1 else None,
                    latency_seconds=sum(timings)/len(timings),
                    latency_definition="Includes preprocessing, model inference, NMS and tile merge; includes first-call warmup",
                    total_inference_seconds=sum(timings), threshold_source=str(threshold_file) if threshold_file else "validation calibration" if calibrate else "fixed .25",
                    sliding_note="Overlapping grid + class-aware NMS; does not guarantee reconstruction of every boundary fragment" if mode == "sliding" else None)
    report = save_report(output, records, confidence, metadata)
    for i, record in enumerate(records[:previews]):
        with Image.open(record["image"]) as image:
            canvas = comparison(image, record["predictions"], confidence)
            canvas.save(output / f"comparison_{i:02}.jpg", quality=95)
    print(f"Evaluation complete: {output}")
    return report
