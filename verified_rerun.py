"""复现实验入口。默认只打印计划，按 CUDA 可用性选择配置，可用 --profile 指定。"""
import argparse
import csv
import os
import random
import shutil
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in (HERE, Path.cwd(), HERE.parent / "CitrusDetection")
             if (p / "citrus" / "experiment.py").is_file()), None)
if ROOT is None:
    raise SystemExit("Run this script from the CitrusDetection project directory.")
sys.path.insert(0, str(ROOT))
from citrus.common import digest, read_json, write_csv, write_json
from citrus.data import write_data_yaml
from citrus.experiment import check_dataset, yaml_file
from citrus.profiles import ARMS, ORDER, SIZES, parameters, resolve_profile, settings, validate_run
from citrus.profiles import tile_sizes, training_size

DATA = {"full": "citdet", "tile": "citdet_tiled"}
# 校验实验使用的数据清单和预训练权重。
HASHES = {
    "full": "2c211986ffbed7042cfcadf90454aa8444c6615e1265ae164167aa20b99d43b7",
    "tile": "0b1b865f2d144fc68771971a16b37b2258750bf069ab1bd20c0300e2014952d5",
    "n": "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",
    "s": "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b",
    "m": "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pretrained(size):
    return ROOT / "models" / "pretrained" / f"yolo26{size}.pt"


def check_sources():
    for key, expected in HASHES.items():
        file = ROOT / "datasets" / DATA[key] / "manifest.json" if key in DATA else pretrained(key)
        require(digest(file) == expected, f"Unexpected file version: {file}")


def prepare(out, device=None):
    """生成本轮划分清单，复用原图和标签。"""
    profile, config = resolve_profile(device=device)
    check_sources()
    source_run = None
    if "reuse_from" in config:
        source_run = out.parent / config["reuse_from"]
        require(source_run.resolve() != out.resolve(), "不能原地复用")
        previous = read_json(source_run / "ready.json")
        require(previous["root"] == str(source_run) and previous["hashes"] == HASHES and
                previous["profile"] == profile and all(previous["config"][k] == config[k] for k in
                ("baseline", "common", "tiling", "subset", "evaluation", "device")), "来源实验或评估条件不一致")
        for g in (*SIZES, "tile"):
            best(source_run, g, config["device"], config=config)
        for g in SIZES:
            for split in ("val", "test"):
                metrics(source_run, g, split, config["device"], config=config)
    manifests = {k: read_json(ROOT / "datasets" / folder / "manifest.json") for k, folder in DATA.items()}
    tile = manifests["tile"]
    require(config["tiling"] == {k: tile[k] for k in ("grid", "overlap")},
            "切片规格和已有数据不一致，请核对预生成的切片")
    counts = config["subset"]
    if counts is not None:
        require(set(counts) == {"train", "val", "test"}, "subset 需设置 train、val、test 图片数量")
        records = []
        for split, n in counts.items():
            pool = sorted((r for r in manifests["full"]["images"] if r["split"] == split), key=lambda r: r["key"])
            require(type(n) is int and 0 < n <= len(pool), f"Invalid subset size: {split}")
            records.extend(random.Random(config["common"]["seed"]).sample(pool, n))
        parents = {r["key"] for r in records}
        manifests["full"]["images"] = records
        tile["images"] = [r for r in tile["images"] if r["parent"] in parents]
    out.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for key, folder in DATA.items():
        source, dest = ROOT / "datasets" / folder, out / "data" / key
        info = manifests[key]
        dest.mkdir(parents=True)
        info["shared_root"] = str(source)
        write_data_yaml(dest / "dataset.yaml", dest)
        descriptor = yaml_file(dest / "dataset.yaml")
        for split in ("train", "val", "test"):
            paths = sorted((source / r["image"]).as_posix() for r in info["images"] if r["split"] == split)
            listing = dest / f"{split}.txt"
            listing.write_text("\n".join(paths) + "\n", encoding="utf-8")
            descriptor[split] = listing.name
        (dest / "dataset.yaml").write_text(yaml.safe_dump(descriptor), encoding="utf-8")
        manifest = dest / "manifest.json"
        if counts is not None:
            info.update(verification_subset=True, source_manifest_sha256=HASHES[key])
        if key == "tile":
            # 保留切片断点对应的原始清单引用。
            original = str(out / "data/full")
            if source_run:
                original = read_json(source_run / "data/tile/manifest.json")["original_root"]
            info.update(original_root=original, original_manifest_sha256=hashes["full"])
        write_json(manifest, info)
        hashes[key] = digest(manifest)
        print(check_dataset(dest / "dataset.yaml"), flush=True)
    files = {f.relative_to(out).as_posix(): digest(f) for f in (out / "data").glob("*/*")
             if f.suffix in (".txt", ".yaml")}
    ready = dict(root=str(out), hashes=HASHES, manifests=hashes, profile=profile, config=config, lists=files)
    if source_run:
        require(previous["manifests"] == hashes, "划分或数据清单与原实验不同")
        ready["reused"] = {}
        for g in (*SIZES, "tile"):
            shutil.copytree(source_run / g, out / g, ignore=shutil.ignore_patterns("last.pt"))
            weights = best(out, g, config["device"], config=config)
            meta = read_json(out / g / "complete.json")
            require(meta["initial_sha256"] == HASHES[meta["scale"]], "原预训练来源不符")
            ready["reused"][g] = digest(weights)
        shutil.copyfile(source_run / "selection.json", out / "selection.json")
        scale = winner(out, config["device"])
        require(read_json(out / "tile/complete.json")["scale"] == scale, "切片权重尺寸不匹配")
        print("已复用", source_run, ready["reused"], flush=True)
    write_json(out / "ready.json", ready)


def check_run(out, device=None):
    ready = read_json(out / "ready.json")
    require(ready["root"] == str(out) and ready["hashes"] == HASHES, "Prepare a new run on this machine")
    profile, current = resolve_profile(device=device if device is not None else ready["config"]["device"])
    require(ready["profile"] == profile and ready["config"] == current,
            "配置与本轮快照不同。请恢复原参数或修改 YAML 的 run 名称后重新准备，避免混用结果。")
    for key in DATA:
        require(digest(out / "data" / key / "manifest.json") == ready["manifests"][key], "Dataset manifest changed")
    for relative, expected in ready.get("lists", {}).items():
        require(digest(out / relative) == expected, f"Dataset split changed: {relative}")
    return current


def print_plan(group, config):
    cfg, policy = parameters(group, config)
    print(yaml.safe_dump(dict(group=group, training=cfg, sampling=policy,
          tiling=config["tiling"], train_sizes=tile_sizes(group, config),
          subset=config["subset"], evaluation=config["evaluation"]),
          allow_unicode=True, sort_keys=False), flush=True)


def best(out, group, device, *, config=None):
    run = out / group
    meta = read_json(run / "complete.json")
    weights = run / "train/weights/best.pt"
    cfg, policy = parameters(group, config) if config else settings(group, device)
    active = config or resolve_profile(device=device)[1]
    require(meta.get("tile_finetune_sizes", []) == tile_sizes(group, active), f"训练尺度不符: {run}")
    require(meta["group"] == group and meta["settings"] == cfg and meta["sampling"] == policy,
            f"Incompatible run: {run}")
    dataset = "tile" if group == "tile" else "full"
    require(meta["manifest_sha256"] == digest(out / "data" / dataset / "manifest.json"),
            f"Dataset mismatch: {run}")
    require(digest(weights) == meta["best_sha256"], f"Checkpoint changed: {weights}")
    return weights


def metrics(out, group, split, device, *, config=None):
    weights = best(out, group, device, config=config)
    config = config or resolve_profile(device=device)[1]
    run = out / group
    report = read_json(run / split / "metrics.json")
    meta = report["metadata"]
    lock = read_json(run / "val/threshold.json")
    records = read_json(out / "data/full/manifest.json")["images"]
    count = sum(r["split"] == split for r in records)
    require(lock["calibrated_on"] == "val" and lock["confidence"] == report["confidence"]
            and all(meta[k] == v for k, v in lock["signature"].items())
            and meta["weights_sha256"] == digest(weights) and meta["manifest_sha256"] == digest(out / "data/full/manifest.json")
            and meta["mode"] == "full" and meta["unit"] == "original_image"
            and meta["split"] == split and meta["imgsz"] == config["common"]["imgsz"]
            and meta["max_det"] == config["common"]["max_det"]
            and all(meta[k] == config["evaluation"][k] for k in ("nms_iou", "candidate_confidence"))
            and meta["images"] == count > 0, f"Report mismatch: {run}/{split}")
    return report


def winner(out, device):
    scores = {g: metrics(out, g, "val", device)["rows"][-1]["map50_95"] for g in SIZES}
    chosen = max(scores, key=scores.get)
    selection = dict(selected_on="val", map50_95=scores, scale=chosen,
                     weights={g: digest(best(out, g, device)) for g in SIZES})
    file = out / "selection.json"
    if file.exists():
        require(read_json(file) == selection, "Validation selection changed")
    else:
        write_json(file, selection)
    print("Selected on validation:", chosen, scores)
    return chosen


def evaluate_group(out, group, split, device, *, progress=None, destination=None):
    from citrus.evaluate import evaluate
    require(group != "tile", "tile is an intermediate checkpoint, not a final arm")
    run = out / group
    if split == "test":
        metrics(out, group, "val", device)
    config = resolve_profile(device=device)[1]
    cfg, _ = parameters(group, config)
    result = evaluate(best(out, group, device), out / "data/full/dataset.yaml", destination or run / split,
                    split=split, calibrate=split == "val", mode="full",
                    threshold_file=run / "val/threshold.json" if split == "test" else None,
                    imgsz=cfg["imgsz"], device=device, progress=progress,
                    max_det=cfg["max_det"], **config["evaluation"])
    resource_file = run / "resources.json"
    if resource_file.exists():
        stats = read_json(resource_file)
        stats[split] = {k: result["metadata"][k] for k in ("fps", "steady_fps", "images", "latency_seconds")}
        write_json(resource_file, stats)
    return result


def resume_info(run, checkpoint, meta):
    epoch = checkpoint["epoch"] + 1
    require(checkpoint.get("optimizer") is not None and 0 < epoch < meta["settings"]["epochs"],
            "断点已结束或缺少优化器，拒绝从头覆盖训练。")
    folder = run / "train"
    state = read_json(folder / f"progress/{epoch:04}.json")
    require(state["epoch"] == epoch and state["last_sha256"] == digest(folder / "weights/last.pt")
            and state["plan_sha256"] == digest(run / "plan.json"), "断点与训练计划或权重不一致")
    if meta["sampling"]:
        require(state["afss_sha256"] == digest(folder / f"afss/state_epoch_{epoch:04}.json"),
                "动态采样状态与断点不一致")
    # 写入 last.pt 后可能尚未更新 best.pt。
    best_file = folder / "weights/best.pt"
    if not best_file.is_file() or digest(best_file) != state["best_sha256"]:
        pending = best_file.with_suffix(".pending")
        require(pending.is_file() and digest(pending) == state["best_sha256"], "最优权重与断点不一致")
        pending.replace(best_file)
    results = folder / "results.csv"
    with results.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    require([int(r["epoch"]) for r in rows[:epoch]] == list(range(1, epoch+1)), "训练记录不连续")
    # 训练器先写 CSV，再保存断点。
    if len(rows) > epoch:
        pending = results.with_suffix(".pending")
        write_csv(pending, rows[:epoch])
        pending.replace(results)
    return state


def train(out, group, device, *, scale=None, selection=None, on_epoch=None, validate=True, resume=False):
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops
    from citrus.trainer import AFSSDetectionTrainer, CitDetTrainer
    run = out / group
    if group not in ARMS and read_json(out / "ready.json").get("reused"):
        raise ValueError("复用轮次禁止重训基线和切片预训练")
    if run.exists() and (not resume or (run / "complete.json").exists()):
        raise FileExistsError(f"已有实验 {run}，未完成的训练可用 --resume 恢复。")
    resuming = resume and run.exists()
    scale = group if group in SIZES else (scale or winner(out, device))
    require(scale in SIZES, "Unknown model size")
    initial = best(out, "tile" if group in ("A", "AB") else scale, device) if group in ARMS else pretrained(scale)
    if group in ARMS:
        require(read_json(initial.parents[2] / "complete.json")["scale"] == scale,
                "Incompatible model size for fine-tuning")
    if group not in ARMS:
        require(digest(initial) == HASHES[scale], "Wrong pretrained weights")
    config = check_run(out, device)
    cfg, policy = parameters(group, config)
    print_plan(group, config)
    data = out / "data" / ("tile" if group == "tile" else "full")
    # AFSS 从数据根目录读取参数，每轮使用独立目录和绝对路径。
    desc = run / "descriptor"
    info = yaml_file(data / "dataset.yaml")
    info["path"] = desc.as_posix()
    for split in ("train", "val", "test"):
        info[split] = (data / info[split]).as_posix()
    meta = dict(group=group, scale=scale, selection=selection, initial=str(initial), initial_sha256=digest(initial),
                settings=cfg, sampling=policy, manifest_sha256=digest(data / "manifest.json"))
    stages = tile_sizes(group, config)
    if stages:
        meta["tile_finetune_sizes"] = stages
    snapshot = dict(profile=read_json(out / "ready.json")["profile"], run=out.name,
                    config=config, **meta)
    snapshot_file = run / "config_snapshot.yaml"

    def save_snapshot():
        pending = snapshot_file.with_suffix(".pending")
        pending.write_text(yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False), encoding="utf-8")
        pending.replace(snapshot_file)

    last = run / "train/weights/last.pt"
    previous = dict(epoch=0, seconds=0., peak_vram_mib=None, devices=[])
    if resuming:
        if not last.exists():
            raise FileNotFoundError(f"{last} 不存在，尚无完整断点。请换新 RUN，原记录保留。")
        plan = read_json(run / "plan.json")
        require(all(plan[k] == v for k, v in meta.items() if k != "selection")
                and yaml_file(snapshot_file)["config"] == config and yaml_file(desc / "dataset.yaml") == info
                and digest(desc / "manifest.json") == meta["manifest_sha256"]
                and (not policy or read_json(desc / "afss_config.json") == policy)
                and ((read_json(desc / "sizes.json") if (desc / "sizes.json").exists() else []) == stages),
                "续训参数或数据已经变化")
        meta["selection"] = snapshot["selection"] = plan["selection"]
        model = YOLO(str(last))
        previous = resume_info(run, model.ckpt, meta)
        print("恢复训练，起始轮次", previous["epoch"]+1, flush=True)
    else:
        desc.mkdir(parents=True)
        (desc / "dataset.yaml").write_text(yaml.safe_dump(info), encoding="utf-8")
        shutil.copyfile(data / "manifest.json", desc / "manifest.json")
        if policy:
            write_json(desc / "afss_config.json", policy)
        if stages:
            write_json(desc / "sizes.json", stages)
        write_json(run / "plan.json", meta)
        save_snapshot()
        model = YOLO(str(initial))
    print("配置快照", snapshot_file, flush=True)
    resources = {}

    def elapsed():
        return previous["seconds"] + time.perf_counter() - start

    def peak(trainer):
        if trainer.device.type == "cuda":
            return max(previous["peak_vram_mib"] or 0, torch.cuda.max_memory_allocated(trainer.device) / 2**20)
        return None

    def checkpoint_metadata(trainer, pending):
        epoch = trainer.epoch + 1
        folder = run / "train"
        state = dict(epoch=epoch, seconds=elapsed(), peak_vram_mib=peak(trainer), devices=resources["devices"],
                     last_sha256=digest(pending), plan_sha256=digest(run / "plan.json"),
                     best_sha256=digest(trainer.best if trainer.best_fitness == trainer.fitness
                                        else folder / "weights/best.pt"))
        if policy:
            state["afss_sha256"] = digest(folder / f"afss/state_epoch_{epoch:04}.json")
        write_json(folder / f"progress/{epoch:04}.json", state)

    def record_effective(trainer):
        import ultralytics
        require(trainer.start_epoch == previous["epoch"] and Path(trainer.save_dir).resolve() == run / "train",
                "训练器恢复位置错误")
        trainer.train_time_start -= previous["seconds"]
        trainer.checkpoint_metadata = checkpoint_metadata
        effective = {k: getattr(trainer.args, k) for k in cfg}
        effective.update(device=str(trainer.device), batch=trainer.batch_size, amp=bool(trainer.amp),
                         workers=trainer.train_loader.num_workers)
        snapshot.update(effective=effective, torch=str(torch.__version__), ultralytics=ultralytics.__version__,
                        hardware=torch.cuda.get_device_name(trainer.device) if trainer.device.type == "cuda" else "CPU")
        resources.update(devices=list(dict.fromkeys([*previous["devices"], snapshot["hardware"]])),
                         parameters=sum(p.numel() for p in trainer.model.parameters()),
                         gflops=get_flops(trainer.model, cfg["imgsz"]) or None, imgsz=cfg["imgsz"],
                         nominal_images=len(trainer.train_loader.dataset))
        if trainer.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(trainer.device)
        save_snapshot()
        print("训练器生效参数", yaml.safe_dump(effective, sort_keys=False), flush=True)

    model.add_callback("on_train_start", record_effective)

    def verify_batch(trainer):
        require(trainer.batch_size == cfg["batch"], "Batch size changed during training")

    model.add_callback("on_train_epoch_start", verify_batch)
    if on_epoch is not None:
        model.add_callback("on_fit_epoch_end", on_epoch)
    start = time.perf_counter()
    options = dict(resume=str(last), device=device) if resuming else dict(project=str(run), name="train", **cfg)
    model.train(data=str(desc / "dataset.yaml"), trainer=AFSSDetectionTrainer if policy else CitDetTrainer,
                **options)
    verify_batch(model.trainer)
    meta["seconds"] = elapsed()
    with (run / "train/results.csv").open(encoding="utf-8-sig") as f:
        epochs = [int(row["epoch"]) for row in csv.DictReader(f)]
    require(epochs == list(range(1, cfg["epochs"] + 1)), f"Incomplete training: {run}")
    if policy:
        logs = [read_json(run / f"train/afss/epoch_{i:04}.json") for i in epochs]
        meta["selected_images"] = [row["selected_images"] for row in logs]
        for i, row in zip(epochs, logs):
            require(row.get("train_imgsz", cfg["imgsz"]) == training_size(stages, i, cfg["imgsz"]),
                    f"训练边长与计划不符: {group} epoch={i}")
            if group in ("control", "A") or i <= policy["warmup_epochs"]:
                require(row["selected_images"] == row["nominal_images"], "Unexpected subsampling")
    meta["best_sha256"] = digest(run / "train/weights/best.pt")
    resources.update(train_seconds=meta["seconds"], epochs=len(epochs), seconds_per_epoch=meta["seconds"]/len(epochs),
                     peak_vram_mib=peak(model.trainer),
                     images_seen=sum(meta["selected_images"]) if policy else resources["nominal_images"]*len(epochs),
                     scoring_seconds=sum(r["scoring_seconds"] for r in logs) if policy else 0.)
    write_json(run / "resources.json", resources)
    print("训练资源统计", resources, flush=True)
    write_json(run / "complete.json", meta)
    if validate and group != "tile":
        evaluate_group(out, group, "val", device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="plan",
                        choices=["plan", "check", "prepare", "train", "val", "test", "summary", "export"])
    parser.add_argument("groups", nargs="*")
    parser.add_argument("--profile", choices=["auto", "cloud", "local"], default="auto")
    parser.add_argument("--run", help="new directory under runs/reruns")
    parser.add_argument("--device", help="single CUDA index, or explicit cpu")
    parser.add_argument("--resume", action="store_true", help="恢复同一 RUN 内未完成的训练")
    args = parser.parse_args()
    profile, config = resolve_profile(args.profile, args.device)
    args.device = config["device"]
    args.run = config["run"] if args.run is None else args.run
    validate_run(args.run)
    print(f"config/{profile}.yaml | run={args.run} | device={args.device}")
    if config["subset"] is not None:
        print("小样本调试，结果不可用于正式对比", config["subset"])
    out = ROOT / "runs/reruns" / args.run
    if args.action == "export":
        from citrus.report import build_report
        report = build_report(out)
        print(report["workbook"], report["archive"], sep="\n")
        return
    if args.action == "plan":
        print("prepare -> train n s m -> train tile control A B AB -> test n s m control A B AB -> summary")
        print(out)
        for group in args.groups or ("n", "A", "B"):
            print_plan(group, config)
        return
    if args.action == "prepare":
        prepare(out, args.device)
        return
    if args.action == "summary":
        check_run(out, args.device)
        for split in ("val", "test"):
            rows = []
            for g in (*SIZES, *ARMS):
                if not (out / g / split / "metrics.json").exists():
                    print(split, g, "pending")
                    continue
                report = metrics(out, g, split, args.device)
                print(split, g, report["rows"][-1]["map50_95"])
                rows.extend(dict(group=g, confidence=report["confidence"], **row) for row in report["rows"])
            if rows:
                write_csv(out / f"{split}.csv", rows)
        return
    os.environ.setdefault("YOLO_OFFLINE", "true")
    import torch
    import ultralytics
    require(ultralytics.__version__ == "8.4.213", "Requires ultralytics==8.4.213")
    print("torch", torch.__version__, "ultralytics", ultralytics.__version__, "CUDA", torch.cuda.is_available())
    if args.action == "check":
        check_sources()
        print("Source manifest and pretrained hashes OK. prepare verifies all data files.")
    require(args.device == "cpu" or (torch.cuda.is_available() and int(args.device) < torch.cuda.device_count()),
            "Requested GPU unavailable. Use --device cpu for CPU checks.")
    if args.action == "check":
        return
    groups = args.groups
    if not groups or len(set(groups)) != len(groups) or any(g not in ORDER for g in groups):
        parser.error(f"Specify unique groups in dependency order: {ORDER}")
    if args.action != "train" and "tile" in groups:
        parser.error("tile is an intermediate stage")
    check_run(out, args.device)
    for key in DATA:
        if key == "full" or "tile" in groups:
            print(check_dataset(out / "data" / key / "dataset.yaml"), flush=True)
    for group in groups:
        if args.action == "train":
            train(out, group, args.device, resume=args.resume)
        else:
            evaluate_group(out, group, args.action, args.device)


if __name__ == "__main__":
    main()
