# -*- coding: utf-8 -*-
"""线段、折线、角度的毫米换算。"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spine_reader.measure_geometry import (
    ANGLE_TOOLS, MIN_POINTS, angle_deg, format_measure, four_point_angle_deg,
    hit_test_segment, measure_values, measurement_segments, open_angle_deg,
    polyline_length_mm, segment_length_mm, snap_axis,
)


class MeasureGeometryTest(unittest.TestCase):
    def test_segment_uses_pixel_spacing(self):
        self.assertAlmostEqual(segment_length_mm((0, 0), (3, 0), (0.8, 1.3)), 2.4)
        self.assertAlmostEqual(segment_length_mm((0, 0), (0, 3), (0.8, 1.3)), 3.9)
        self.assertAlmostEqual(segment_length_mm((1, 2), (4, 6), (0.8, 1.3)), math.hypot(2.4, 5.2))
        self.assertAlmostEqual(segment_length_mm((4, 6), (1, 2), (0.8, 1.3)), math.hypot(2.4, 5.2))
        self.assertEqual(segment_length_mm((2, 2), (2, 2), (0.8, 1.3)), 0.0)

    def test_polyline_sums_segments(self):
        points = [(0, 0), (3, 0), (3, 3), (0, 3)]
        self.assertAlmostEqual(polyline_length_mm(points, (1.0, 1.0)), 9.0)
        self.assertAlmostEqual(polyline_length_mm(points, (0.5, 2.0)), 3 * 0.5 + 3 * 2.0 + 3 * 0.5)
        self.assertEqual(polyline_length_mm([(1, 1)], (1.0, 1.0)), 0.0)

    def test_angle_vertex_is_the_middle_point(self):
        self.assertAlmostEqual(angle_deg((0, 0), (4, 0), (4, 4), (1.0, 1.0)), 90.0)
        self.assertAlmostEqual(angle_deg((0, 0), (4, 0), (8, 0), (1.0, 1.0)), 180.0)
        self.assertAlmostEqual(angle_deg((0, 0), (4, 0), (0, 0), (1.0, 1.0)), 0.0)
        # 各向异性像素间距下按毫米计算：两条边为 3.2 mm 与 (3.2, 5.2) mm，而不是 45°。
        self.assertAlmostEqual(angle_deg((0, 0), (4, 0), (0, 4), (0.8, 1.3)),
                               math.degrees(math.atan2(5.2, 3.2)))
        self.assertAlmostEqual(angle_deg((0, 0), (4, 0), (0, 4), (1.0, 1.0)), 45.0)
        self.assertEqual(angle_deg((4, 0), (4, 0), (0, 0), (1.0, 1.0)), 0.0)   # 顶点与起点重合

    def test_values_and_labels(self):
        self.assertEqual(measure_values("line", [(0, 0), (3, 0)], (1.0, 1.0)),
                         {"kind": "线段", "length_mm": 3.0, "angle_deg": None})
        self.assertEqual(measure_values("polyline", [(0, 0), (1, 0), (1, 2)], (1.0, 1.0)),
                         {"kind": "折线", "length_mm": 3.0, "angle_deg": None})
        angle = measure_values("angle", [(0, 0), (4, 0), (4, 4)], (1.0, 1.0))
        self.assertEqual((angle["kind"], angle["length_mm"]), ("三点角", None))
        self.assertAlmostEqual(angle["angle_deg"], 90.0)
        self.assertEqual(measure_values("line", [(0, 0)], (1.0, 1.0))["length_mm"], None)
        self.assertEqual(format_measure("line", [(0, 0), (3, 0)], (1.0, 1.0)), "3.00 mm")
        self.assertEqual(format_measure("angle", [(0, 0), (4, 0), (4, 4)], (1.0, 1.0)), "90.0°")
        self.assertEqual(format_measure("polyline", [(2, 2)], (1.0, 1.0)), "")

    def test_hit_test(self):
        self.assertTrue(hit_test_segment((5, 0.4), (0, 0), (10, 0), 0.5))
        self.assertFalse(hit_test_segment((5, 0.6), (0, 0), (10, 0), 0.5))
        self.assertFalse(hit_test_segment((11, 0), (0, 0), (10, 0), 0.5))   # 线段之外
        self.assertTrue(hit_test_segment((0.3, 0.4), (0, 0), (0, 0), 0.5))  # 退化为点

    def test_open_and_cobb_use_intersection_rays_and_allow_obtuse_angles(self):
        # 第一条线段的交点在 B；第二条从交点向右上方延伸，所测内角为 135°。
        points = [(0, 0), (4, 0), (4, 0), (8, 4)]
        self.assertAlmostEqual(open_angle_deg(points, (1, 1)), 135)
        self.assertAlmostEqual(open_angle_deg(points, (0.5, 2)),
                               180 - math.degrees(math.atan2(8, 2)))
        # 端点的先后顺序不改变这些位于交点单侧的射线。
        for reordered in (points[1::-1] + points[2:], points[:2] + points[3:1:-1],
                          points[2:] + points[:2]):
            self.assertAlmostEqual(open_angle_deg(reordered, (1, 1)), 135)
        for kind in ("open_angle", "cobb"):
            values = measure_values(kind, points, (1, 1))
            self.assertIsNone(values["length_mm"])
            self.assertAlmostEqual(values["angle_deg"], 135)
            self.assertEqual(format_measure(kind, points, (1, 1)), "135.0°")

    def test_open_angle_intersection_uses_farther_segment_end(self):
        # 两条直线交点在两段之外；原始 AB 和 CD 同向时向量夹角为45°，
        # 但从交点指向两段的射线形成135°。
        points = [(-4, 0), (-2, 0), (2, 2), (4, 4)]
        self.assertAlmostEqual(open_angle_deg(points, (1, 1)), 135)
        # 交点位于 AB 内部，朝较长的一侧测量。
        points = [(-1, 0), (4, 0), (0, 1), (1, 2)]
        self.assertAlmostEqual(open_angle_deg(points, (1, 1)), 45)

    def test_parallel_new_angles_are_zero_and_degenerate_edges_have_no_result(self):
        for points in (
                [(0, 0), (2, 0), (0, 1), (2, 1)],
                [(0, 0), (2, 0), (3, 0), (5, 0)],
                [(0, 0), (2, 0), (2, 1), (0, 1)],
                [(0, 0), (1, 0), (0, 1), (1, 1 + 1e-13)]):
            self.assertEqual(open_angle_deg(points, (1, 1)), 0)
        for points in (
                [(0, 0), (0, 0), (1, 0), (1, 2)],
                [(0, 0), (2, 0), (1, 2), (1, 2)],
                [(0, 0), (2, 0), (1, 2)]):
            self.assertIsNone(open_angle_deg(points, (1, 1)))
            for kind in ("open_angle", "cobb"):
                self.assertEqual(format_measure(kind, points, (1, 1)), "")
        self.assertIsNone(open_angle_deg([(0, 0), (1, 0), (0, 0), (1, 1)], (0, 1)))
        self.assertIsNone(open_angle_deg([(0, 0), (1, 0), (0, 0), (float("nan"), 1)], (1, 1)))
        # 原有三点角函数对零长边的既有接口仍返回0。
        self.assertEqual(angle_deg((0, 0), (0, 0), (1, 1), (1, 1)), 0)

    def test_four_point_angle_uses_eight_endpoints_and_four_midpoints(self):
        points = [(0, -1), (0, 1), (4, -1), (4, 1),
                  (3, 0), (5, 0), (7, 4), (9, 4)]
        self.assertEqual(MIN_POINTS["four_point_angle"], 8)
        self.assertEqual(MIN_POINTS["open_angle"], 4)
        self.assertEqual(MIN_POINTS["cobb"], 4)
        self.assertTrue({"angle", "open_angle", "cobb", "four_point_angle"} <= ANGLE_TOOLS)
        self.assertAlmostEqual(four_point_angle_deg(points, (1, 1)), 135)
        self.assertAlmostEqual(four_point_angle_deg(points, (0.5, 2)),
                               180 - math.degrees(math.atan2(8, 2)))
        self.assertAlmostEqual(measure_values("four_point_angle", points, (1, 1))["angle_deg"], 135)
        self.assertEqual(format_measure("four_point_angle", points, (1, 1)), "135.0°")
        self.assertIsNone(four_point_angle_deg(points[:7], (1, 1)))
        coincident_midpoints = [(0, -1), (0, 1), (-1, 0), (1, 0)] + points[4:]
        self.assertIsNone(four_point_angle_deg(coincident_midpoints, (1, 1)))
        collapsed_pair = [points[0], points[0]] + points[2:]
        self.assertIsNone(four_point_angle_deg(collapsed_pair, (1, 1)))

    def test_segments_keep_independent_edges_and_include_midlines(self):
        points = [(0, -1), (0, 1), (4, -1), (4, 1),
                  (3, 0), (5, 0), (7, 4), (9, 4)]
        for kind in ("open_angle", "cobb"):
            segments = measurement_segments(kind, points[:4])
            self.assertEqual(segments, [(points[0], points[1]), (points[2], points[3])])
            self.assertNotIn((points[1], points[2]), segments)
            self.assertEqual(measurement_segments(kind, points[:3]), [(points[0], points[1])])
        segments = measurement_segments("four_point_angle", points)
        self.assertEqual(segments, [
            (points[0], points[1]), (points[2], points[3]), ((0, 0), (4, 0)),
            (points[4], points[5]), (points[6], points[7]), ((4, 0), (8, 4)),
        ])
        self.assertEqual(measurement_segments("four_point_angle", points[:4]), segments[:3])
        self.assertEqual(measurement_segments("line", points[:3]), [(points[0], points[1])])
        self.assertEqual(measurement_segments("angle", points[:3]),
                         [(points[0], points[1]), (points[1], points[2])])
        self.assertEqual(measurement_segments("polyline", points[:3]),
                         [(points[0], points[1]), (points[1], points[2])])
        self.assertEqual(measurement_segments("four_point_angle", points[:1]), [])
        self.assertEqual(measurement_segments("unknown", points), [])

    def test_snap_axis_chooses_nearest_physical_axis(self):
        self.assertEqual(snap_axis((1, 2), (5, 5), (1, 1)), (5, 2))
        self.assertEqual(snap_axis((1, 2), (5, 5), (0.5, 2)), (1, 5))
        self.assertEqual(snap_axis((1, 2), (-3, -1), (1, 1)), (-3, 2))
        self.assertEqual(snap_axis((1, 2), (4, 5), (1, 1)), (4, 2))
        self.assertEqual(snap_axis((1, 2), (1, 2), (0.5, 2)), (1, 2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
