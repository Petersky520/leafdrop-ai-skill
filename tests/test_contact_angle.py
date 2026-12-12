import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "leafdrop-ai" / "scripts"))

from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from leafdrop_core import contact_angle as ca


def spot():
    image = Image.new("RGB", (320, 260), "white")
    ImageDraw.Draw(image).ellipse((90, 60, 230, 200), fill="black")
    return image


class VisionTests(unittest.TestCase):
    def test_layer_one_all_15(self):
        result = ca.run_benchmark_calibration()
        self.assertTrue(result.passed)
        self.assertEqual(len(result.records), 15)
        self.assertLess(result.mae_deg, 1)
        self.assertLess(result.max_error_deg, 2)
        self.assertAlmostEqual(result.rmse_deg**2, np.mean([r["error_deg"]**2 for r in result.records]))

    def test_eight_orientations(self):
        for angle in (0, 45, 90, 135, 180, -45, -90, -135):
            with self.subTest(angle=angle):
                m = ca.measure_contact_angle(ca.generate_synthetic_droplet_target(76, angle))
                self.assertAlmostEqual(m.theta_avg, 76, delta=.5)
                self.assertLess(abs((m.orientation_correction_deg-angle+180) % 360-180), .2)
                self.assertEqual(m.perspective_mode, "SIDE_VIEW")

    def test_explicit_oblique_boundaries_and_shallow_footprint(self):
        for angle, pitch in [(60, 4), (45, -32), (30, 24), (112, 18)]:
            with self.subTest(angle=angle, pitch=pitch):
                image = ca.generate_oblique_droplet_target(angle, pitch, roll_deg=3)
                m = ca.measure_contact_angle(image, camera_pitch_deg=pitch)
                self.assertEqual(m.perspective_mode, "OBLIQUE_CORRECTED")
                self.assertAlmostEqual(m.theta_avg, angle, delta=.7)
                self.assertAlmostEqual(ca.correct_oblique_contact_angle(m.apparent_theta_avg, pitch), m.theta_avg)
        self.assertEqual(ca.measure_contact_angle(image, camera_pitch_deg=-3.99).perspective_mode, "SIDE_VIEW")

    def test_automatic_oblique(self):
        for angle, pitch in ((30, 24), (60, 16), (60, 24), (45, 32)):
            m = ca.measure_contact_angle(ca.generate_oblique_droplet_target(angle, pitch))
            self.assertEqual(m.perspective_mode, "OBLIQUE_CORRECTED")
            self.assertAlmostEqual(m.estimated_pitch_deg, pitch, delta=1)
            self.assertAlmostEqual(m.theta_avg, angle, delta=.6)

    def test_top_down_only_sizes_and_no_decay(self):
        im = ca.generate_synthetic_droplet_target(95)
        for frame, opts in [(spot(), {}), (im, {"camera_pitch_deg": 32.01})]:
            m = ca.measure_contact_angle(frame, **opts)
            self.assertEqual(m.perspective_mode, "TOP_DOWN_FALLBACK")
            self.assertIsNone(m.theta_avg)
            self.assertGreater(m.base_width_px, 100)
            self.assertIn("顶视", m.warnings[0])
            self.assertEqual(ca.render_annotated_image(m).mode, "RGB")
            with self.assertRaises(ValueError):
                ca.measure_contact_angle(frame, allow_top_down_fallback=False, **opts)
        series = ca.analyze_image_sequence([im, spot(), im])
        self.assertEqual(len(series.frames), 3)
        for k in ("k_decay_s_inv", "theta0_deg", "theta_inf_deg", "delta_theta_30s", "delta_theta_30s_source"):
            self.assertIsNone(series[k])

    def test_wide_drop_without_knee_window(self):
        m = ca.measure_contact_angle(ca.generate_synthetic_droplet_target(45, width=2400, height=900))
        self.assertGreater(m.base_width_px, 1325)
        self.assertAlmostEqual(m.theta_avg, 45, delta=.3)

    def test_both_polarities_and_four_methods(self):
        dark = ca.generate_synthetic_droplet_target(75, -3)
        for method, field in (("ellipse", "theta_ellipse_avg"), ("circle", "theta_circle"),
                              ("height_width", "theta_height_width"), ("polynomial", "theta_poly_avg")):
            m = ca.measure_contact_angle(ImageOps.invert(dark), polarity="bright_drop", fit_method=method)
            self.assertAlmostEqual(m.theta_avg, m[field])
            self.assertAlmostEqual(m.theta_avg, 75, delta=2)
            for name, value in m.items():
                if name.startswith("theta_"):
                    self.assertTrue(0 <= value <= 180)
        m = ca.measure_contact_angle(dark)
        annotated = ca.render_annotated_image(m)
        self.assertEqual(annotated.size, m.rotated_image.size)
        self.assertGreater(np.sum((np.array(annotated) != np.array(m.rotated_image))), 1000)
        self.assertTrue(np.any(np.all(np.asarray(annotated) == [255, 235, 18], axis=-1)))

    def test_off_center_needle_and_frame_band(self):
        im = ca.generate_synthetic_droplet_target(55, center_x_fraction=.22)
        self.assertAlmostEqual(ca.measure_contact_angle(im).theta_avg, 55, delta=.5)
        im = ca.generate_synthetic_droplet_target(90)
        ImageDraw.Draw(im).rectangle((318, 0, 322, 180), fill="black")
        self.assertAlmostEqual(ca.measure_contact_angle(im).theta_avg, 90, delta=.5)
        im = ca.generate_synthetic_droplet_target(85, 35)
        ImageDraw.Draw(im).rectangle((0, 0, 639, 5), fill="black")
        self.assertAlmostEqual(ca.measure_contact_angle(im).theta_avg, 85, delta=.7)

    def test_roi_manual_baseline_and_clipping(self):
        im = ca.generate_synthetic_droplet_target(90)
        m = ca.measure_contact_angle(im, manual_baseline=(40, 340, 600, 340), roi=(30, 30, 580, 400))
        self.assertAlmostEqual(m.theta_avg, 90, delta=.5)
        self.assertEqual(m.baseline_confidence, "MANUAL")
        with self.assertRaisesRegex(ValueError, "触及"):
            ca.measure_contact_angle(im, roi=(200, 0, 400, 470))
        for opts in (dict(roi=(-1, 0, 100, 100)), dict(baseline_y_offset=31),
                     dict(baseline_tilt_offset=-11), dict(camera_pitch_deg=91)):
            with self.assertRaises(ValueError):
                ca.measure_contact_angle(im, **opts)

    def test_sequence_observed_and_extrapolated(self):
        demo = ca.generate_demo_droplet("dynamic_spreading")
        m = ca.analyze_image_sequence(demo.frames, demo.timestamps_s)
        self.assertEqual(len(m.frames), 8)
        self.assertAlmostEqual(m.k_decay_s_inv, .102, delta=.005)
        self.assertGreater(m.delta_theta_30s, 60)
        self.assertIn("实测", m.delta_theta_30s_source)
        short = ca.analyze_image_sequence(demo.frames[:5], demo.timestamps_s[:5])
        self.assertIn("推算", short.delta_theta_30s_source)
        self.assertAlmostEqual(short.delta_theta_30s, m.delta_theta_30s, delta=2)
        with self.assertRaises(ValueError):
            ca.analyze_image_sequence(demo.frames, [1]*8)

    def test_video_missing_lazy_dependency(self):
        with patch.dict(sys.modules, {"cv2": None}), self.assertRaisesRegex(ImportError, "opencv-python-headless"):
            ca.sample_video("movie.mp4")

    def test_grade_boundaries(self):
        self.assertEqual([ca.classify_wetting_grade(a) for a in (0, 10, 60, 90, 120, 150)],
                         ["超亲水", "易润湿", "中等润湿", "轻度疏水", "强疏水", "超疏水"])
