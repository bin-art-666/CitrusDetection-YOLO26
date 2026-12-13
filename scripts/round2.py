"""第二、三轮共用的四组微调入口，适用于 Linux 单卡。"""
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import verified_rerun as pipeline
from citrus.common import digest, read_json


def log(*args):
    print(datetime.now().astimezone().isoformat(timespec="seconds"), *args, flush=True)


def run(config):
    out = ROOT / "runs/reruns" / config["run"]
    device = config["device"]
    if "reuse_from" not in config or config["subset"] is not None:
        raise ValueError("必须配置全量数据与 reuse_from")

    def cli(*args, stream=None):
        log(*args)
        subprocess.run([sys.executable, "-u", "main.py", *args, "--profile", "cloud"],
                       cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)

    cli("check")
    if not out.exists():
        cli("prepare")
    pipeline.check_run(out, device)
    reused = read_json(out / "ready.json")["reused"]
    scale = pipeline.winner(out, device)
    for name in (*pipeline.SIZES, "tile"):
        pipeline.require(digest(pipeline.best(out, name, device)) == reused[name], "来源权重改变")
    for group in ("control", "A", "B", "AB"):
        folder = out / group
        pipeline.check_run(out, device)
        with (out / f"{group}.log").open("a", encoding="utf8") as stream:
            if not (folder / "complete.json").is_file():
                cli("train", group, "--resume", stream=stream)
            meta = read_json(folder / "complete.json")
            parent = "tile" if group in ("A", "AB") else scale
            pipeline.require(meta["initial_sha256"] == reused[parent], "微调初始权重不符")
            for split in ("val", "test"):
                if not (folder / split / "metrics.json").is_file():
                    cli(split, group, stream=stream)
                result = pipeline.metrics(out, group, split, device)
                log(group, split, "mAP50-95", result["rows"][-1]["map50_95"])
    cli("summary")
    cli("export")
    archive = out / f"{out.name}_results.zip"
    checksum = digest(archive)
    (out / "archive.sha256").write_text(f"{checksum}  {archive.name}\n", encoding="ascii")
    log("COMPLETE", checksum)


if __name__ == "__main__":
    import fcntl
    os.environ.update(YOLO_OFFLINE="true", MPLBACKEND="Agg", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    _, config = pipeline.resolve_profile("cloud")
    base = ROOT / "runs/reruns"
    base.mkdir(parents=True, exist_ok=True)
    with (base / (config["run"] + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(config)
