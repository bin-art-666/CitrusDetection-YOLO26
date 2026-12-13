"""校验并打包第四轮评估记录和权重。"""
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED
from round4 import check, cfg, out, src, ROOT, read_json, digest, weights, require


def export():
    check()
    require((out/"comparison.csv").is_file(), "第四轮尚未完成")
    choice = read_json(out/"selection.json")
    require(choice["split"] == "val" and choice["plan"] == digest(out/"plan.json") and
            max(choice["scores"], key=lambda v: v["val_map"])["tile_weight"] == choice["tile_weight"],
            "验证集选型有误")
    for group in ("control", "p2", "m_fused", "control_fused", "p2_fused"):
        folder = out/group
        lock = read_json(folder/"val/threshold.json")
        sig = lock["signature"]
        require(sig["model"] == digest(weights(group.split("_")[0])) and
                sig["plan"] == choice["plan"] and lock["calibrated_on"] == "val", group)
        if group.endswith("_fused"):
            require(sig["tile_weight"] == choice["tile_weight"] and sig["tile"] == digest(weights("tile")), group)
        for split, count in (("val", 93), ("test", 119)):
            info = read_json(folder/split/"metrics.json")
            meta = info["metadata"]
            require(all(meta[k] == v for k,v in sig.items()) and meta["split"] == split and
                    info["confidence"] == lock["confidence"] and meta["images"] == count, group)
    archive = out/(out.name+"_results.zip")
    require(not archive.exists(), "已有归档")
    files = {p.relative_to(out).as_posix():p for p in out.rglob("*") if p.is_file()
             and not p.name.endswith((".tmp", ".partial"))}
    for name in ("m", "tile"):
        files[name+"/train/weights/best.pt"] = weights(name)
        for f in ("complete.json", "config_snapshot.yaml", "train/results.csv"):
            files[name+"/"+f] = src/name/f
    for folder in ("m/val", "m/test", "data/full", "data/tile"):
        for p in (src/folder).iterdir():
            if p.is_file():
                files[p.relative_to(src).as_posix()] = p
    for p in [*sorted((ROOT/"citrus").glob("*.py")), ROOT/"scripts/round4.py", Path(__file__).resolve(),
              ROOT/"verified_rerun.py", ROOT/"requirements.txt", ROOT/"config/round4.yaml", ROOT/"config/cloud.yaml"]:
        files["source/"+p.relative_to(ROOT).as_posix()] = p
    for p in (ROOT/".deploy").glob("v4_*"):
        if p.suffix in (".log", ".exit"):
            files["logs/"+p.name] = p
    for name in ("before_round2.tgz", "before_round3.tgz"):
        p = ROOT/".deploy"/name
        if p.is_file():
            files["history/"+name] = p
    partial = archive.with_suffix(".partial")
    with ZipFile(partial, "x", compression=ZIP_DEFLATED, compresslevel=3) as z:
        for name, p in sorted(files.items()):
            require(p.resolve().is_relative_to(ROOT) and p.is_file(), name)
            kind = ZIP_STORED if p.suffix in (".pt", ".jpg", ".png", ".tgz") else ZIP_DEFLATED
            z.write(p, name, compress_type=kind)
    with ZipFile(partial) as z:
        require(z.testzip() is None, "CRC failed")
    partial.rename(archive)
    (out/"archive.sha256").write_text(f"{digest(archive)}  {archive.name}\n", encoding="ascii")
    print(archive, archive.stat().st_size, len(files), flush=True)


if __name__ == "__main__":
    export()
