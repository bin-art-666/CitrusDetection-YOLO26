"""对比 YOLO26m 普通微调与增加 P2 检测层的效果。"""
import copy
import csv
import gc
import time
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import init_seeds

from .common import NAMES, digest, read_json, write_json
from .trainer import CitDetTrainer


def construct(parent, p2):
    spec = copy.deepcopy(parent.yaml)
    if (parent.stride.tolist() != [8, 16, 32] or parent.names != NAMES or
            spec["scale"] != "m" or spec["head"][-1][0] != [16, 19, 22] or len(parent.model) != 24):
        raise ValueError("Expected a two-class YOLO26m parent with strides 8,16,32")
    if p2:
        # P2 分支拼接后与原 P3 的输入通道数一致。
        # 保留原来三个尺度的检测头参数。
        spec["head"][-1:] = [
            [16, 1, "Conv", [128, 1, 1]],                     # 23 调整 P3 通道
            [-1, 1, "nn.Upsample", [None, 2, "nearest"]],    # 24 上采样
            [2, 1, "Conv", [128, 1, 1]],                      # 25 调整浅层特征通道
            [[24, 25], 1, "Concat", [1]],                    # 26 拼接特征
            [[26, 16, 19, 22], 1, "Detect", ["nc"]],         # 27 四尺度检测
        ]
    net = DetectionModel(copy.deepcopy(spec), nc=2, ch=3, verbose=False)
    net.names = NAMES.copy()
    dest = net.state_dict()
    moved = {}
    for key, tensor in parent.state_dict().items():
        new = key
        if p2 and key.startswith("model.23."):
            fields = key.split(".")
            fields[1], fields[3] = "27", str(int(fields[3])+1)
            new = ".".join(fields)
        if new not in dest or tensor.shape != dest[new].shape or new in moved:
            raise ValueError(f"Unsafe weight transfer {key} -> {new}")
        moved[new] = tensor
    extra = sorted(set(dest)-set(moved))
    if any(not (k.startswith(("model.23.", "model.25.")) or
                (k.startswith("model.27.") and k.split(".")[3] == "0")) for k in extra):
        raise RuntimeError("Unexpected randomly initialized weights")
    dest.update(moved)
    net.load_state_dict(dest, strict=True)
    current = net.state_dict()
    if any(not torch.equal(v, current[k]) for k, v in moved.items()):
        raise RuntimeError("Parent parameters did not transfer exactly")
    strides = net.stride.tolist()
    if strides != ([4, 8, 16, 32] if p2 else [8, 16, 32]):
        raise RuntimeError(f"Unexpected strides {strides}")
    return net, spec, dict(transferred=len(moved), new_tensors=extra, strides=strides,
                           parameters=sum(p.numel() for p in net.parameters()))


def train_one(group, out, data, parent, cfg, source):
    root = out/group
    options = {**source["common"], **cfg["train"], "device": cfg["device"]}
    if options["imgsz"] != cfg["fusion"]["imgsz"]:
        raise ValueError("Train/validation size mismatch")
    if (root/"complete.json").exists():
        saved = read_json(root/"complete.json")
        if not (saved["settings"] == options and saved["initial_sha256"] == digest(parent)
                and saved["best_sha256"] == digest(root/"train/weights/best.pt")):
            raise RuntimeError("Existing run differs from requested training")
        return
    root.mkdir(exist_ok=False)
    trainer = CitDetTrainer(overrides=dict(**options, data=str(data), model=str(parent),
                                         project=str(root), name="train", exist_ok=False))
    if Path(trainer.save_dir).resolve() != (root/"train").resolve():
        raise RuntimeError("Unexpected output directory")
    init_seeds(options["seed"], deterministic=True)
    trainer.model, spec, transfer = construct(YOLO(str(parent)).model, group=="p2")
    init_seeds(options["seed"], deterministic=True)
    (root/"model.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf8")
    meta = dict(group=group, initial_sha256=digest(parent), settings=options, transfer=transfer,
                plan=digest(out/"plan.json"))
    write_json(root/"config_snapshot.json", meta)
    print("Starting", group, options, "strides", transfer["strides"], "transferred", transfer["transferred"], flush=True)

    def check_batch(t):
        if t.batch_size != options["batch"] or t.train_loader.dataset.imgsz != options["imgsz"]:
            raise RuntimeError("Batch or image size changed")
        t._oom_retries = 3

    trainer.add_callback("on_train_epoch_start", check_batch)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.train()
    elapsed = time.perf_counter()-start
    with (root/"train/results.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if [int(r["epoch"]) for r in rows] != list(range(1,options["epochs"]+1)):
        raise RuntimeError("Incomplete training")
    best = max(rows, key=lambda r:float(r["metrics/mAP50-95(B)"]))
    meta.update(seconds=elapsed, peak_mib=torch.cuda.max_memory_allocated()/2**20,
                best_sha256=digest(root/"train/weights/best.pt"), peak_epoch=int(best["epoch"]))
    write_json(root/"complete.json", meta)
    print("Finished", group, elapsed, "peak", meta["peak_epoch"], flush=True)


def train_pair(out, data, parent, cfg, source):
    for group in ("control", "p2"):
        train_one(group, out, data, parent, cfg, source)
        gc.collect()
        torch.cuda.empty_cache()
