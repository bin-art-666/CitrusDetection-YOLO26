"""检查数据与运行环境，汇总检测结果。"""
from __future__ import annotations

import importlib
import platform
import sys
from pathlib import Path

from .common import ROOT, dataset_root, digest, label_path, path, read_json, read_labels, split_images, write_csv


def yaml_file(filename):
    import yaml
    return yaml.safe_load(path(filename).read_text(encoding="utf-8-sig"))


def fusion_version_matches(recorded, current):
    """兼容第四轮归档与仅翻译了注释的融合脚本，其他版本须完全一致。"""
    return recorded == current or (recorded, current) == (
        "782b9c573b335cdd9bbc89adc72a1d27e9c4aeb8153a20291912b4a865474e98",
        "b0f48dba2f67186f6a0b62ed07b798fd1e1035d0309dbc6d70af236c62041bac",
    )


def environment_report():
    result = dict(python=sys.version, executable=sys.executable, platform=platform.platform(), packages={})
    for name in ("torch", "torchvision", "ultralytics", "numpy", "PIL", "yaml", "matplotlib", "cv2"):
        try:
            module = importlib.import_module(name)
            result["packages"][name] = getattr(module, "__version__", "installed")
            if name == "torch":
                result["cuda_available"] = module.cuda.is_available()
                result["gpu"] = module.cuda.get_device_name(0) if module.cuda.is_available() else None
        except Exception as exc:
            result["packages"][name] = {"error": str(exc)}
    return result


def check_dataset(data_file):
    from PIL import Image
    root = dataset_root(data_file)
    manifest = read_json(root / "manifest.json")
    source = Path(manifest.get("shared_root", root))
    by_image = {r["image"]: r for r in manifest["images"]}
    if len(by_image) != len(manifest["images"]):
        raise ValueError("Duplicate manifest entry")
    tree_groups, parents, file_hashes, counts = {}, {}, {}, {}
    actual = set()
    for split in ("train", "val", "test"):
        images = split_images(data_file, split)
        tree_groups[split], parents[split], file_hashes[split] = set(), set(), set()
        box_count = 0
        for filename in images:
            relative = filename.relative_to(source).as_posix()
            actual.add(relative)
            record = by_image[relative]
            if record["split"] != split:
                raise ValueError("Manifest/split mismatch")
            with Image.open(filename) as image:
                if list(image.size) != [record["width"], record["height"]]:
                    raise ValueError(f"Dimension mismatch: {filename}")
                labels = read_labels(label_path(filename), *image.size)
            if len(labels) != record["boxes"]:
                raise ValueError(f"Label count mismatch: {filename}")
            if digest(label_path(filename)) != record["label_sha256"]:
                raise ValueError(f"Labels changed since preparation: {filename}")
            box_count += len(labels)
            tree_groups[split].add(record["tree_id"])
            parents[split].add(record.get("parent", record["key"]))
            if "sha256" in record:
                actual_hash = digest(filename)
                if actual_hash != record["sha256"]:
                    raise ValueError(f"Image changed since preparation: {filename}")
                file_hashes[split].add(actual_hash)
        label_files = set((root / "labels" / split).rglob("*.txt"))
        if source == root and label_files != {label_path(p) for p in images}:
            raise ValueError(f"Orphan/missing labels in {split}")
        counts[split] = dict(images=len(images), boxes=box_count)
    if actual != set(by_image):
        raise ValueError("Manifest contains missing images")
    if tree_groups["train"] & tree_groups["val"]:
        raise ValueError("Tree leakage between train and validation")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if parents[a] & parents[b] or file_hashes[a] & file_hashes[b]:
            raise ValueError(f"Image/parent leakage: {a}/{b}")
    if manifest["unit"] == "tile":
        local = root.parent / "citdet" / "manifest.json"
        original = (local if root.name == "citdet_tiled" and local.is_file()
                    else Path(manifest["original_root"]) / "manifest.json")
        if digest(original) != manifest["original_manifest_sha256"]:
            raise ValueError("Original dataset changed after tiling")
    return dict(root=str(root), unit=manifest["unit"], splits=counts,
                official_tree_overlap=len(manifest.get("official_tree_overlap", [])))


def pretrained(scale):
    for candidate in (ROOT / "models" / "pretrained" / f"yolo26{scale}.pt",
                      ROOT / "scripts" / f"yolo26{scale}.pt", ROOT / f"yolo26{scale}.pt"):
        if candidate.is_file():
            return candidate
    return ROOT / "models" / "pretrained" / f"yolo26{scale}.pt"


def fetch_weights(scales):
    import shutil
    from ultralytics.utils.downloads import attempt_download_asset
    folder = ROOT / "models" / "pretrained"
    folder.mkdir(parents=True, exist_ok=True)
    for scale in scales:
        destination = folder / f"yolo26{scale}.pt"
        source = pretrained(scale)
        if source.is_file() and source != destination:
            shutil.copy2(source, destination)
        elif not destination.exists():
            attempt_download_asset(str(destination))
        if not destination.is_file():
            raise FileNotFoundError(f"Download did not produce {destination}")
        print(f"{destination} sha256={digest(destination)}")


def collect_results(evaluation_root="runs/eval", output="runs/report/experiment_comparison.csv"):
    rows, signatures = [], set()
    for file in sorted(path(evaluation_root).rglob("metrics.json")):
        report = read_json(file)
        meta = report["metadata"]
        signatures.add((meta["split"], meta["unit"], meta["manifest_sha256"], meta["ap_protocol"] if "ap_protocol" in meta else report["ap_protocol"]))
        for row in report["rows"]:
            rows.append(dict(experiment=file.parent.name, split=meta["split"], unit=meta["unit"],
                             mode=meta["mode"], confidence=report["confidence"], **row))
    if not rows:
        raise ValueError("No real evaluation reports found; no placeholder metrics are generated")
    # 按数据划分和标注单位分开汇总。
    if len(signatures) != 1:
        raise ValueError("Mixed evaluation protocols; collect a directory containing one split/GT unit/dataset only")
    write_csv(path(output), rows)
    print(f"Collected actual results: {path(output)}")
