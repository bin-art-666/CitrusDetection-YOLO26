"""第四轮依次执行融合校准、训练和评估。"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.update(YOLO_OFFLINE="true", MPLBACKEND="Agg", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from PIL import Image
import verified_rerun as pipe
from citrus.common import ROOT, digest, read_json, write_csv, write_json, split_images, read_labels, label_path
from citrus.evaluate import comparison
from citrus.experiment import fusion_version_matches
from citrus.inference import Detector
from citrus.fusion import sliced, fuse
from citrus.metrics import confidence_curves, save_report, summarize

cfg = pipe.yaml_file("config/round4.yaml")
for name in ("run", "source"):
    pipe.validate_run(cfg[name])
base = ROOT/"runs/reruns"
src, out = base/cfg["source"], base/cfg["run"]
data = src/"data/full/dataset.yaml"
fc, device = cfg["fusion"], cfg["device"]
require = pipe.require
require(src.resolve() != out.resolve(), "必须使用新目录")


def check():
    ready = read_json(src/"ready.json")
    config = ready["config"]
    require(ready["root"] == str(src) and ready["hashes"] == pipe.HASHES, "原数据来源不符")
    require(config["subset"] is None and config["device"] == device, "源配置不匹配")
    require(all(config["common"][k] == fc[k] for k in ("imgsz", "max_det")) and
            all(config["evaluation"][k] == fc[k] for k in ("candidate_confidence", "nms_iou")), "评估参数变化")
    for k, value in ready["lists"].items():
        require(digest(src/k) == value, "原数据划分发生变化")
    hashes = {}
    for g in ("m", "tile"):
        hashes[g] = digest(pipe.best(src, g, device, config=config))
        require(read_json(src/g/"complete.json")["scale"] == "m", "模型尺寸不匹配")
    for split in ("val", "test"):
        pipe.metrics(src, "m", split, device, config=config)
    plan = dict(config=cfg, weights=hashes, manifest=digest(data.parent/"manifest.json"),
                fusion_sha256=digest(ROOT/"citrus/fusion.py"))
    if out.exists():
        saved = read_json(out/"plan.json")
        require(fusion_version_matches(saved.pop("fusion_sha256", None), plan.pop("fusion_sha256")),
                "融合脚本版本与第四轮记录不符")
        require(saved == plan, "配置、数据或权重发生变化")
    else:
        print(pipe.check_dataset(data), flush=True)
        out.mkdir()
        write_json(out/"plan.json", plan)
    return config


def weights(g):
    if g in ("m", "tile"):
        return src/g/"train/weights/best.pt"
    f = out/g/"train/weights/best.pt"
    require(digest(f) == read_json(out/g/"complete.json")["best_sha256"], "微调权重已变化")
    return f


def predict(g, split):
    # 原始 m 直接复用第一轮整图预测和实测耗时。
    if g == "m":
        p = src/g/split
        return read_json(p/"predictions.json"), read_json(p/"metrics.json")["metadata"]["total_inference_seconds"]
    det = Detector(weights(g), fc["imgsz"], device, fc["candidate_confidence"], fc["nms_iou"], fc["max_det"])
    records, seconds = [], 0.
    for i, file in enumerate(split_images(data, split), 1):
        with Image.open(file) as original:
            image = original.convert("RGB")
        start = time.perf_counter()
        boxes = sliced(det, image, fc) if g == "tile" else det.predict(image)
        seconds += time.perf_counter()-start
        records.append(dict(image=str(file), width=image.width, height=image.height,
                            targets=read_labels(label_path(file), *image.size), predictions=boxes))
        if i % 20 == 0:
            print(g, split, i, "images", flush=True)
    return records, seconds


def combine(full, tile, weight):
    a, b = full[0], tile[0]
    require(len(a) == len(b), "图像数量不一致")
    start = time.perf_counter()
    merged = []
    for x, y in zip(a, b):
        require(x["image"] == y["image"] and x["targets"] == y["targets"], "图像或坐标不匹配")
        merged.append(dict(x, predictions=fuse(x["predictions"], y["predictions"], weight, fc)))
    return merged, full[1]+tile[1]+time.perf_counter()-start


def evaluate(name, split, result, full, weight=None):
    records, seconds = result
    root = out/name
    dest = root/split
    signature = dict(model=digest(weights(full)), tile=digest(weights("tile")) if weight else None,
                     tile_weight=weight, fusion_config=fc, manifest=digest(data.parent/"manifest.json"),
                     plan=digest(out/"plan.json"))
    if split == "val":
        conf = confidence_curves(records)["best"]
        write_json(dest/"threshold.json", dict(confidence=conf, calibrated_on="val", signature=signature))
    else:
        lock = read_json(root/"val/threshold.json")
        require(lock["calibrated_on"] == "val" and lock["signature"] == signature, "阈值未锁定")
        conf = lock["confidence"]
    meta = dict(**signature, split=split, images=len(records), unit="original_image",
                total_inference_seconds=seconds, fps=len(records)/seconds,
                timing="Sum of branch times and merge time for fusion; includes warmup")
    report = save_report(dest, records, conf, meta)
    for i, rec in enumerate(records[:3]):
        with Image.open(rec["image"]) as image:
            comparison(image, rec["predictions"], conf).save(dest/f"comparison_{i:02}.jpg", quality=94)
    print(name, split, report["rows"][-1], flush=True)


def calibrate():
    full, tile = predict("m", "val"), predict("tile", "val")
    write_json(out/"cache/tiles_val.json", tile)
    scores = []
    for weight in fc["tile_weights"]:
        combined = combine(full, tile, weight)
        score = summarize(combined[0])["rows"][-1]["map50_95"]
        scores.append(dict(tile_weight=weight, val_map=score))
        print(scores[-1], flush=True)
    choice = max(scores, key=lambda x: x["val_map"])["tile_weight"]
    evaluate("m_fused", "val", combine(full, tile, choice), "m", choice)
    write_json(out/"selection.json", dict(split="val", scores=scores, tile_weight=choice,
               cache_sha256=digest(out/"cache/tiles_val.json"), plan=digest(out/"plan.json")))


def finish():
    sel = read_json(out/"selection.json")
    cache = out/"cache/tiles_val.json"
    require(sel["split"] == "val" and sel["plan"] == digest(out/"plan.json") and
            sel["cache_sha256"] == digest(cache), "验证集选型记录不匹配")
    w = sel["tile_weight"]
    for split in ("val", "test"):
        tile = read_json(cache) if split == "val" else predict("tile", split)
        if split == "test":
            evaluate("m_fused", split, combine(predict("m", split), tile, w), "m", w)
        for g in ("control", "p2"):
            full = predict(g, split)
            evaluate(g, split, full, g)
            evaluate(g+"_fused", split, combine(full, tile, w), g, w)
    rows = []
    for g in ("m", "m_fused", "control", "control_fused", "p2", "p2_fused"):
        for split in ("val", "test"):
            folder = (src if g=="m" else out)/g/split
            m = read_json(folder/"metrics.json")
            rows.append(dict(group=g, split=split, fps=m["metadata"]["fps"], confidence=m["confidence"],
                             **m["rows"][-1]))
    write_csv(out/"comparison.csv", rows)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("calibrate", "train", "evaluate"))
    args = parser.parse_args()
    with (base/(out.name+".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = check()
        if args.action == "calibrate":
            require(not (out/"selection.json").exists(), "已锁定融合比例")
            calibrate()
        elif args.action == "train":
            from citrus.p2 import train_pair
            train_pair(out, data, weights("m"), cfg, source)
        else:
            require(not (out/"comparison.csv").exists(), "已完成")
            finish()
