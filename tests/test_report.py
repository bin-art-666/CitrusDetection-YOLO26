"""检查断点恢复和离线汇总。"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from citrus.common import digest, write_json
from citrus.report import SIX, build_report, collect, tables_for
from verified_rerun import resume_info


class ReportTests(unittest.TestCase):
    def test_selection_uses_validation_even_if_test_ranking_differs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            manifests = {}
            for key in ("full", "tile"):
                file = out / "data" / key / "manifest.json"
                write_json(file, {})
                manifests[key] = digest(file)
            hashes = {g: g for g in ("n", "s", "m")}
            write_json(out / "ready.json", dict(config={"device": "cpu"}, manifests=manifests, hashes=hashes))
            for g in hashes:
                write_json(out / g / "complete.json", dict(scale=g, initial_sha256=g))
                for split in ("val", "test"):
                    write_json(out / g / split / "metrics.json", {})

            def scores(folder, group, split, device, **kwargs):
                chosen = "s" if split == "val" else "m"
                return {"rows": [{"map50_95": .8 if group == chosen else .4}]}

            with patch("verified_rerun.best"), patch("verified_rerun.metrics", side_effect=scores):
                self.assertEqual(collect(out)[-1], "s")

    def test_partial_export_and_size_filter(self):
        stages = {g: dict(scale=g if g in "nsm" else "s", seconds=10, settings={"epochs": 2})
                  for g in SIX}
        stages["tile"] = dict(scale="s", seconds=20, settings={"epochs": 2})
        stages["B"]["scale"] = "n"
        def result(value):
            row = dict(class_id="all", targets=8, precision=.5, recall=.4, f1=.44, map50=.9, map50_95=value)
            return dict(confidence=.35, rows=[row], metadata={"fps": 10})
        scores = dict(val={g: result(.8 if g == "s" else .3) for g in SIX},
                      test={g: result(.8 if g == "n" else .2) for g in SIX if g != "AB"})
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            tables, resources = tables_for(out, stages, scores, "s")
            self.assertEqual(len(tables["尺寸对比"][1]), 3)
            self.assertEqual([r[1] for r in tables["改进对比"][1]], ["s", "s"])
            self.assertEqual(resources["A"]["seconds"], 30)
            self.assertEqual(resources["B"]["seconds"], 20)
            self.assertEqual(tables["运行进度"][1][5][2], "待测试")

    def test_pending_report_zip(self):
        ready = {"profile": "local", "config": {"subset": {"train": 2}}}
        with tempfile.TemporaryDirectory() as tmp, patch("citrus.report.collect",
                return_value=(ready, {}, {"val": {}, "test": {}}, None)):
            out = Path(tmp)
            write_json(out / "ready.json", ready)
            (out / "datasets").mkdir()
            (out / "datasets/photo.jpg").write_bytes(b"image")
            result = build_report(out)
            with ZipFile(result["workbook"]) as book:
                self.assertIsNone(book.testzip())
                self.assertEqual(len([k for k in book.namelist() if k.startswith("xl/worksheets/sheet")]), 6)
            with ZipFile(result["archive"]) as archive:
                self.assertIsNone(archive.testzip())
                self.assertIn("report/comparison.xlsx", archive.namelist())
                self.assertNotIn("datasets/photo.jpg", archive.namelist())

    def test_checkpoint_requires_matching_sampler_and_trims_only_uncommitted_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            train = run / "train"
            (train / "weights").mkdir(parents=True)
            write_json(run / "plan.json", {"scale": "n"})
            state = train / "afss/state_epoch_0001.json"
            write_json(state, {"scores": [1.]})
            last = train / "weights/last.pt"
            last.write_bytes(b"saved")
            pending = train / "weights/best.pending"
            pending.write_bytes(b"saved")
            write_json(train / "progress/0001.json", dict(epoch=1, last_sha256=digest(last),
                       best_sha256=digest(last), plan_sha256=digest(run / "plan.json"), afss_sha256=digest(state)))
            results = train / "results.csv"
            results.write_text("epoch,time\n1,1.1\n2,2.2\n", encoding="utf8")
            checkpoint = dict(epoch=0, optimizer={"state": {}})
            meta = dict(settings={"epochs": 3}, sampling={"seed": 42})
            write_json(state, {"scores": [0.]})
            with self.assertRaisesRegex(ValueError, "动态采样"):
                resume_info(run, checkpoint, meta)
            self.assertIn("2,2.2", results.read_text(encoding="utf8"))
            write_json(state, {"scores": [1.]})
            self.assertEqual(resume_info(run, checkpoint, meta)["epoch"], 1)
            self.assertEqual(results.read_text(encoding="utf-8-sig"), "epoch,time\n1,1.1\n")
            self.assertEqual((train / "weights/best.pt").read_bytes(), b"saved")
            with self.assertRaises(ValueError):
                resume_info(run, dict(epoch=1, optimizer=None), meta)
