"""检查第四轮的坐标映射和融合评分。"""
import unittest

from citrus.fusion import fuse, project, suppress
from citrus.common import ROOT, digest
from citrus.experiment import fusion_version_matches


class FusionTests(unittest.TestCase):
    def test_archived_fusion_version(self):
        archived = "782b9c573b335cdd9bbc89adc72a1d27e9c4aeb8153a20291912b4a865474e98"
        current = digest(ROOT / "citrus/fusion.py")
        self.assertTrue(fusion_version_matches(archived, current))
        self.assertTrue(fusion_version_matches(current, current))
        self.assertFalse(fusion_version_matches(archived, "0" * 64))
        self.assertFalse(fusion_version_matches("0" * 64, current))

    cfg = dict(nms_iou=.5, pair_iou=.5, max_det=1000, candidate_confidence=.001)

    def test_original_coordinates_and_interior_boundaries(self):
        data = [[0, 0, 8, 10, .8, 1], [15, 15, 27, 28, .9, 0]]
        self.assertEqual(project(data, (30, 20, 60, 50), (60, 50), 3), [[0, .9, 45, 35, 57, 48]])
        self.assertEqual(project(data[:1], (0, 0, 30, 30), (60, 50), 3), [[1, .8, 0, 0, 8, 10]])

    def test_weighted_coordinates(self):
        f = [[1, .8, 10, 10, 30, 30]]
        t = [[1, .6, 12, 10, 32, 30]]
        rows = fuse(f, t, .5, self.cfg)
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0][1], .7)
        self.assertAlmostEqual(rows[0][2], (10*.4+12*.3)/.7)
        self.assertEqual(f[0][1], .8)

    def test_same_object_and_class_separation(self):
        a = [0, .8, 10, 10, 30, 30]
        b = [1, .6, 10, 10, 30, 30]
        self.assertEqual(len(suppress([a, a, b], self.cfg)), 2)
        self.assertEqual(len(fuse([a], [b], .5, self.cfg)), 2)
        self.assertEqual(fuse([], [], .5, self.cfg), [])
        self.assertAlmostEqual(fuse([], [b], .65, self.cfg)[0][1], .39)

    def test_limit_and_separate_neighbors(self):
        a = [0, .8, 10, 10, 30, 30]
        b = [0, .7, 25, 10, 45, 30]
        self.assertEqual(len(fuse([a, b], [a], .5, self.cfg)), 2)
        self.assertEqual(len(fuse([a, b], [a], .5, dict(self.cfg, max_det=1))), 1)
        with self.assertRaises(ValueError):
            fuse([], [], 2, self.cfg)
