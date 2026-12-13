"""检查 Notebook 流程，不启动训练。"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import verified_rerun as pipeline
from citrus.common import ROOT, read_json
from citrus.lab import choose, prerequisite
from citrus.profiles import parameters, resolve_profile


class NotebookTests(unittest.TestCase):
    def test_scale_schedule_only_for_tile_finetuning(self):
        from citrus.profiles import training_size, tile_sizes, validate_tile_sizes
        data = {"tile_finetune_sizes": [[5, 1664], [10, 1536]]}
        validate_tile_sizes(data["tile_finetune_sizes"], 30, 1280)
        for group in pipeline.ORDER:
            sizes = tile_sizes(group, data)
            actual = [training_size(sizes, e, 1280) for e in (1, 5, 6, 10, 11, 30)]
            self.assertEqual(actual, [1664, 1664, 1536, 1536, 1280, 1280]
                             if group in ("A", "AB") else [1280]*6)
            self.assertEqual(tile_sizes(group, {}), [])
        for bad in ([[5, 1500]], [[30, 1664]], [[5, 1664], [4, 1536]], [[3, 1280]]):
            with self.assertRaises(ValueError):
                validate_tile_sizes(bad, 30, 1280)

    def test_early_afss(self):
        from citrus.afss import AFSSSchedule, AFSSConfig
        schedule = AFSSSchedule([str(i) for i in range(20)],
                                AFSSConfig(warmup_epochs=3, easy_fraction=.7, update_interval=5))
        for epoch in range(3):
            selected = schedule.select(epoch)
            self.assertEqual(len(selected), 20)
            schedule.complete(epoch, selected)
            self.assertEqual(schedule.needs_update(epoch), epoch == 2)
        schedule.update([(1., 1.)]*20)
        self.assertEqual(len(schedule.select(3)), 14)

    def test_six_complete_notebooks(self):
        files = sorted(ROOT.glob("0[1-6]*.ipynb"))
        self.assertEqual(len(files), 6)
        for file, group in zip(files, ("n", "s", "m", "A", "B", "AB")):
            cells = read_json(file)["cells"]
            code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
            compile(code, str(file), "exec")
            self.assertIn(f'Experiment("{group}",', code)
            self.assertIn("profile=PROFILE", code)
            steps = [code.index(step) for step in ("exp.setup()", "exp.fit()", 'exp.evaluate("val")',
                                                    'exp.evaluate("test")', "exp.show_test()")]
            self.assertEqual(steps, sorted(steps))

    def test_comparison_never_starts_training(self):
        file = ROOT / "07_Comparison.ipynb"
        code = "\n".join("".join(c["source"]) for c in read_json(file)["cells"] if c["cell_type"] == "code")
        compile(code, str(file), "exec")
        self.assertIn("build_report(", code)
        self.assertNotIn(".fit(", code)
        self.assertNotIn(".train(", code)

    def test_profiles_are_independent_and_share_settings(self):
        _, cloud = resolve_profile("cloud")
        _, local = resolve_profile("local")
        self.assertNotEqual(local["run"], cloud["run"])
        self.assertEqual(local["device"], "cpu")
        self.assertIsNotNone(local["subset"])
        self.assertIsNone(cloud["subset"])
        cloud["baseline"]["epochs"] = 77
        cloud["common"]["batch"] = 6
        cloud["afss"]["easy_fraction"] = .31
        for group in pipeline.ORDER:
            options, policy = parameters(group, cloud)
            self.assertEqual(options["batch"], 6)
            if group in pipeline.ARMS:
                self.assertEqual(options["nbs"], 6)
                self.assertEqual(policy["easy_fraction"], .31 if group in ("B", "AB") else 1.)
            else:
                self.assertEqual(options["epochs"], 77)
        self.assertNotEqual(parameters("n", local)[0]["epochs"], 77)

    def test_profile_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            resolve_profile("cloud", "cpu")
        with self.assertRaises(ValueError):
            resolve_profile("local", "0")

    def test_bad_box_never_reaches_preview(self):
        from PIL import Image
        from citrus.inference import draw_prediction, valid_box
        self.assertFalse(valid_box(.9, 18, 4, 13, 26))
        self.assertFalse(valid_box(.9, 1, 4, 13, float("nan")))
        _, counts = draw_prediction(Image.new("RGB", (64, 64)),
                                    [[0, .9, 18, 4, 13, 26], [1, .8, 3, 2, 8, 15]], .25)
        self.assertEqual(sum(counts.values()), 1)

    def test_fallback_and_selection(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(pipeline, "winner", return_value="s") as pick:
            out = Path(folder)
            for group in pipeline.SIZES:
                self.assertEqual(choose(out, group, "0"), (group, "baseline"))
                self.assertIsNone(prerequisite(group, group))
                self.assertEqual(choose(out, "B", "0")[0], "m")
                (out/group/"val").mkdir(parents=True)
                (out/group/"val/metrics.json").touch()
            pick.assert_not_called()
            for group, parent in (("A", "tile"), ("B", "s"), ("AB", "tile")):
                self.assertEqual(choose(out, group, "0"), ("s", "current_validation"))
                self.assertEqual(prerequisite(group, "s"), parent)

    def test_single_baseline_test_never_requires_other_models(self):
        with patch.object(pipeline, "winner", side_effect=AssertionError("other sizes required")), \
             patch.object(pipeline, "metrics") as check, patch.object(pipeline, "best"), \
             patch("citrus.evaluate.evaluate") as evaluate:
            pipeline.evaluate_group(Path("example"), "n", "test", "0")
            check.assert_called_once_with(Path("example"), "n", "val", "0")
            self.assertEqual(evaluate.call_args.kwargs["threshold_file"], Path("example/n/val/threshold.json"))
