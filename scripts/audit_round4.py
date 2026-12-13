"""从归档预测复核第四轮评估结果。"""
import csv
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from citrus.common import ROOT, digest, write_csv
from citrus.metrics import box_iou
from citrus.experiment import yaml_file

GROUPS = ("m", "m_fused", "control", "control_fused", "p2", "p2_fused")
PAIRS = (("m_fused", "m"), ("p2", "control"), ("p2_fused", "control_fused"),
         ("control_fused", "control"), ("p2_fused", "p2"), ("p2_fused", "m"))


def measure(records, trees, weights):
    """按类别贪心匹配，按果树配对重采样并计算 AP。"""
    samples, hits, small = [], 0, 0
    for rec in records:
        tree = trees[Path(rec["image"]).name]
        p = np.asarray(rec["predictions"], float).reshape(-1, 6)
        p = p[np.argsort(-p[:, 1], kind="stable")]
        t = np.asarray(rec["targets"], float).reshape(-1, 5)
        sides = np.sqrt((t[:, 3]-t[:, 1])*(t[:, 4]-t[:, 2]))*1280/max(rec["width"], rec["height"])
        small += int((sides < 16).sum())
        iou = box_iou(p[:, 2:], t[:, 1:])
        iou[p[:, 0, None] != t[None, :, 0]] = 0
        correct = np.zeros((len(p), 10), dtype=bool)
        if len(t) and len(p):
            for h, threshold in enumerate(np.linspace(.50, .95, 10)):
                work = iou.copy()
                for i in np.flatnonzero(work.max(1) >= threshold):
                    k = work[i].argmax()
                    if work[i, k] >= threshold:
                        correct[i, h] = True
                        work[:, k] = 0
                        if h == 0 and p[i, 1] >= .25 and sides[k] < 16:
                            hits += 1
        samples.append((p[:, :2], correct, t[:, 0], np.full(len(p), tree), np.full(len(t), tree)))
    pred, ok, classes, ip, it = [np.concatenate(x) for x in zip(*samples)]
    scores = np.zeros(len(weights))
    recall_grid = np.linspace(0, 1, 101)
    for cat in (0, 1):
        mask = pred[:, 0] == cat
        order = np.argsort(-pred[mask, 1], kind="stable")
        matches = ok[mask][order]
        ids = ip[mask][order]
        totals = weights @ np.bincount(it[classes == cat], minlength=weights.shape[1])
        positive = [np.flatnonzero(matches[:, k]) for k in range(10)]
        if totals.min() == 0:
            raise ValueError("Bootstrap replicate with missing class")
        for u, w in enumerate(weights):
            ranks = w[ids].cumsum()
            for hit in positive:
                mass = w[ids[hit]]
                keep = mass > 0
                tp = mass[keep].cumsum()
                precision = tp/ranks[hit[keep]]
                envelope = np.append(np.maximum.accumulate(precision[::-1])[::-1], 0)
                scores[u] += envelope[np.searchsorted(tp/totals[u], recall_grid)].mean()*5
    return scores, hits, small


def verify(d):
    archive = d/(d.name+"_results.zip")
    assert digest(archive) == (d/"archive.sha256").read_text().split()[0]
    results, comparisons = [], []
    with ZipFile(archive) as z:
        assert z.testzip() is None
        def read(name):
            return json.loads(z.read(name))
        def sha(name):
            return hashlib.sha256(z.read(name)).hexdigest()
        plan = read("plan.json")
        assert plan["config"] == yaml_file("config/round4.yaml")
        assert sha("data/full/manifest.json") == plan["manifest"]
        choice = read("selection.json")
        assert choice["split"] == "val" and choice["plan"] == sha("plan.json")
        assert choice["tile_weight"] == max(choice["scores"], key=lambda x:x["val_map"])["tile_weight"]
        for g in ("m", "tile", "control", "p2"):
            meta = read(g+"/complete.json")
            assert sha(g+"/train/weights/best.pt") == meta["best_sha256"]
            if g in plan["weights"]:
                assert plan["weights"][g] == meta["best_sha256"]
            else:
                assert meta["initial_sha256"] == plan["weights"]["m"]
                assert meta["transfer"]["strides"] == ([4, 8, 16, 32] if g == "p2" else [8, 16, 32])
                assert meta["transfer"]["transferred"] == 768
                train = list(csv.DictReader(z.read(g+"/train/results.csv").decode("utf8").splitlines()))
                assert [int(r["epoch"]) for r in train] == list(range(1, meta["settings"]["epochs"]+1))
        assert read("control/complete.json")["settings"] == read("p2/complete.json")["settings"]
        for split, count in (("val", 93), ("test", 119)):
            trees = {r["key"]: r["tree_id"] for r in read("data/full/manifest.json")["images"] if r["split"] == split}
            indices = {name: i for i, name in enumerate(sorted(set(trees.values())))}
            trees = {k: indices[v] for k, v in trees.items()}
            n = len(indices)
            weights = np.ones((1, n))
            if split == "test":
                rng = np.random.default_rng(42)
                weights = np.vstack([weights, rng.multinomial(n, [1/n]*n, size=1000)])
            scores = {}
            reference = None
            for g in GROUPS:
                folder = f"{g}/{split}/"
                report = read(folder+"metrics.json")
                meta = report["metadata"]
                lock = read(g+"/val/threshold.json")
                assert lock["calibrated_on"] == "val" and lock["confidence"] == report["confidence"]
                assert all(meta[k] == v for k, v in lock["signature"].items())
                if g != "m":
                    assert meta["model"] == read(g.split("_")[0]+"/complete.json")["best_sha256"]
                    if g.endswith("_fused"):
                        assert meta["tile"] == plan["weights"]["tile"] and meta["tile_weight"] == choice["tile_weight"]
                rows = read(folder+"predictions.json")
                assert len(rows) == meta["images"] == len(trees) == count
                actual = {Path(row["image"]).name: row["targets"] for row in rows}
                assert actual.keys() == trees.keys()
                if reference is None:
                    reference = actual
                assert actual == reference
                scores[g], hits, total = measure(rows, trees, weights)
                overall = report["rows"][-1]
                assert abs(scores[g][0]-100*overall["map50_95"]) < 1e-8
                results.append(dict(group=g, split=split, map50_95_pct=scores[g][0],
                                    map50_pct=100*overall["map50"], f1_pct=100*overall["f1"],
                                    small_recall_pct=100*hits/total, small_tp=hits, small_gt=total,
                                    fps=meta["fps"], confidence=report["confidence"]))
                print(split, g, round(scores[g][0], 4), hits, total, round(meta["fps"], 2), flush=True)
            if split == "test":
                for g, ref in PAIRS:
                    delta = scores[g]-scores[ref]
                    low, high = np.percentile(delta[1:], [2.5, 97.5])
                    comparisons.append(dict(group=g, reference=ref, delta_pp=delta[0], low_pp=low,
                                            high_pp=high, trees=n, draws=len(delta)-1))
                    print(g, ref, delta[0], low, high)
        for name in z.namelist():
            if name.endswith((".pt",".csv",".log",".exit",".yaml","metrics.json","threshold.json",
                              "complete.json","comparison_00.jpg","plan.json","selection.json","config_snapshot.json")):
                if not (d/name).resolve().is_relative_to(d.resolve()):
                    raise ValueError(name)
                z.extract(name, d)
    write_csv(d/"verified_scores.csv", results)
    write_csv(d/"paired_bootstrap.csv", comparisons)
    print("VERIFIED", flush=True)


if __name__ == "__main__":
    verify(ROOT/"runs/downloads"/yaml_file("config/round4.yaml")["run"])
