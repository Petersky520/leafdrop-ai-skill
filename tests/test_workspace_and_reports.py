import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "leafdrop-ai" / "scripts"))

from copy import deepcopy
import json
import tempfile
from unittest.mock import patch

from leafdrop_core import contact_angle as ca
from leafdrop_core import report_exporter as reports
from leafdrop_core import workspace as w


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/"state.json"
        self.ws = w.Workspace(self.path)
        self.change = dict(operation="update", run_id=1, objectives={"contact_angle_deg": 77})

    def test_preview_commit_atomic_replace_and_stale_guard(self):
        before = w.Workspace(self.path)
        preview = self.ws.edit([self.change])
        self.assertEqual(preview.status, "preview_required")
        self.assertIn("79.5888 → 77", preview.preview)
        self.assertFalse(self.path.exists())
        self.assertEqual(self.ws.dataset()["rows"][0]["contact_angle_deg"], 79.5888)
        result = self.ws.edit([self.change], confirm=True)
        self.assertEqual(result.status, "committed")
        self.assertEqual(w.Workspace(self.path).dataset()["rows"][0]["contact_angle_deg"], 77)
        with self.assertRaisesRegex(RuntimeError, "过期"):
            before.edit([self.change], confirm=True)
        self.assertRaises(RuntimeError, w.Workspace, self.path, preview.revision)
        self.assertEqual(w.Workspace(self.path, result.revision).revision, result.revision)

    def test_failure_before_replace_leaves_previous_bytes_and_no_lock(self):
        self.ws.submit(self.ws.state, "init", "新建", 1, True)
        original = self.path.read_bytes()
        with patch.object(w.os, "replace", side_effect=OSError("disk error")), self.assertRaises(OSError):
            self.ws.edit([self.change], confirm=True)
        self.assertEqual(original, self.path.read_bytes())
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_batch_rollback_id_uniqueness_limits_and_add(self):
        self.ws.submit(self.ws.state, "init", "新建", 1, True)
        original = self.path.read_bytes()
        changes = [dict(operation="update", run_id=i+1, note="校验") for i in range(21)]
        invalid = dict(operation="update", run_id=2, params={"oil_phase_pct": -1})
        for batch in ([], changes, [self.change, invalid], [self.change, self.change]):
            with self.assertRaises(ValueError):
                self.ws.edit(batch, confirm=True)
            self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(self.ws.edit(changes[:20], confirm=True).affected_count, 20)
        dataset = self.ws.dataset()
        row, meta = dataset["rows"][0], dataset["meta"]
        add = dict(operation="add", params={k: row[k] for k in meta["feature_cols"]},
                   objectives={k: row[k] for k in meta["all_objectives"]})
        self.ws.edit([dict(operation="delete", run_id=32), add], confirm=True)
        self.assertEqual(self.ws.dataset()["rows"][-1]["run_id"], 33)

    def test_top_down_blocks_angle_changes(self):
        self.ws.state["latest_measurement"] = dict(perspective_mode="TOP_DOWN_FALLBACK")
        with self.assertRaisesRegex(ValueError, "TOP_DOWN_FALLBACK"):
            self.ws.edit([self.change], confirm=True)
        self.assertFalse(self.path.exists())
        self.ws.edit([dict(operation="update", run_id=1, objectives={w.FIELD: 36})], confirm=True)
        self.assertEqual(self.ws.dataset()["rows"][0][w.FIELD], 36)

    def test_field_clear_invalidation_and_reset(self):
        proposed = self.ws.state
        self.ws.dataset()["results"]["ledger"] = {"outdated": True}
        self.ws.edit([dict(operation="update", run_id=1, objectives={w.FIELD: 50})], confirm=True)
        self.assertEqual(self.ws.dataset()["results"], {})
        self.ws.edit([dict(operation="update", run_id=1, clear_field_retention=True)], confirm=True)
        self.assertNotIn(w.FIELD, self.ws.dataset()["rows"][0])
        self.ws.submit(w.initial_state(), "workspace init", "reset", 1, True)
        self.assertEqual(self.ws.state, w.initial_state())
        self.assertNotEqual(self.ws.state, proposed)

    def test_physical_statistics_and_pair_operations(self):
        pairs = [dict(reference_angle_deg=10, leafdrop_angle_deg=11),
                 dict(reference_angle_deg=20, leafdrop_angle_deg=19),
                 dict(reference_angle_deg=30, leafdrop_angle_deg=30)]
        stats = w.compute_pair_statistics(pairs)
        self.assertAlmostEqual(stats.mae_deg, 2/3)
        self.assertAlmostEqual(stats.rmse_deg, (2/3)**.5)
        self.assertEqual(stats.bias_deg, 0)
        self.assertEqual(stats.loa_lower_deg, -1.96)
        self.assertEqual(stats.loa_upper_deg, 1.96)
        self.assertAlmostEqual(stats.r2, 190**2/(200*182))
        self.assertIsNone(w.compute_pair_statistics([]).mae_deg)
        self.assertIsNone(w.compute_pair_statistics(pairs[:1]).r2)
        new, _ = w.change_pairs(w.example_pairs(), "add", surface="A", reference_angle_deg=60, leafdrop_angle_deg=58)
        new, _ = w.change_pairs(new, "update", 7, notes="校正")
        self.assertEqual(new[-1]["notes"], "校正")
        new, _ = w.change_pairs(new, "delete", 6)
        self.assertEqual(new[-1]["pair_id"], 6)
        self.assertEqual(w.change_pairs(new, "reset")[0], w.example_pairs())

    def test_html_svg_xss_and_bom(self):
        attack = '<script>alert(1)</script>"&\n| [x](bad)'
        pairs = w.example_pairs()
        pairs[0]["notes"] = attack
        path = self.path.with_suffix(".html")
        geo = ca.run_benchmark_calibration([60], [0])
        reports.export_calibration_report_html(geo, pairs, path)
        html = path.read_text(encoding="utf-8")
        self.assertGreaterEqual(html.count("<svg"), 2)
        for value in ("Layer 1", "Layer 2", "Bland–Altman", "&lt;script&gt;", "&quot;&amp;"):
            self.assertIn(value, html)
        self.assertNotIn("<script", html)
        reports.export_calibration_report_html(geo, pairs, path, "markdown")
        self.assertTrue(path.read_bytes().startswith(b"\xef\xbb\xbf"))
        md = path.read_text(encoding="utf-8-sig")
        self.assertNotIn("<script", md)
        self.assertIn(r"\|", md)
        pairs[0]["notes"] = "=bad()"
        reports.export_calibration_report_html(geo, pairs, path, "csv")
        self.assertIn("'=bad()", path.read_text(encoding="utf-8-sig"))

    def test_embedded_wetting_report_and_summary(self):
        demo = ca.generate_demo_droplet("dynamic_spreading")
        result = ca.analyze_image_sequence(demo.frames[:3], demo.timestamps_s[:3])
        result["warnings"].append("<script>alert(1)</script>")
        path = self.path.with_suffix(".html")
        reports.export_wetting_report_html(result, path)
        text = path.read_text(encoding="utf-8")
        for marker in ("data:image/png;base64,iVBOR", "<polyline", "theta_circle", "&lt;script&gt;"):
            self.assertIn(marker, text)
        self.assertNotIn("<script", text)
        state = deepcopy(self.ws.state)
        state["latest_measurement"] = dict(result, annotated_png=reports.annotated_base64(result))
        state["datasets"][state["active_case"]]["rows"][0]["measurement_source"] = "<script>alert(1)</script>"
        reports.export_comprehensive_report_html(state, path)
        html = path.read_text(encoding="utf-8")
        self.assertIn("data:image/png;base64", html)
        self.assertNotIn("<script", html)
        self.assertIn("试验来源", html)
