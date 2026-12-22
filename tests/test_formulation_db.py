import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "leafdrop-ai" / "scripts"))

import csv
import tempfile
from unittest.mock import patch

from leafdrop_core import formulation_db as db


class FormulationTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.meta = db.load_builtin_dataset()
        self.params = {key: self.rows[0][key] for key in self.meta["feature_cols"]}
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"实验表.csv"

    def test_catalog_and_reproducible_cases(self):
        self.assertEqual(len(db.ADJUVANT_DB), 52)
        self.assertEqual(len(db.CROP_WETTABILITY_PROFILES), 4)
        self.assertEqual({k for k in db.ADJUVANT_DB if db.is_high_risk_adjuvant(k)},
                         {"np_10", "dmf", "toluene", "xylene", "op_10", "nmp", "triton_x100"})
        for key, n, seed, angle in zip(db.BUILTIN_CASES, (32, 30, 28), (114, 286, 389), (79.5888, 50.627, 50.6763)):
            rows, meta = db.load_builtin_dataset(key)
            self.assertEqual((len(rows), meta["seed"]), (n, seed))
            self.assertEqual(rows[0]["contact_angle_deg"], angle)
            self.assertEqual(meta["data_disclaimer"], db.DATA_DISCLAIMER)
            self.assertEqual(db.load_builtin_dataset(key)[0], rows)
            db.export_dataset(rows, meta, self.path)
            self.assertEqual(db.load_user_dataset(self.path)[0], rows)

    def test_normalized_alias_and_replacement_order(self):
        self.assertEqual(db.get_adjuvant("ＡＰＧ－０８１０")["key"], "apg_0810")
        self.assertTrue(db.is_high_risk_adjuvant("ＮＰ－１０"))
        self.assertIsNone(db.get_adjuvant("unlisted"))
        rec = db.recommend_green_adjuvants(replace_key="NP-10", allow_silicone=False, top_k=12)
        scores = [r["suitability_score"] for r in rec]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertGreater(len(rec), 5)
        self.assertTrue(all(r["key"] != "trisiloxane_silwet" and r["eco_score_reduction"] > 0 for r in rec))

    def test_csv_bom_chinese_headers_and_gb18030(self):
        db.export_dataset(self.rows, self.meta, self.path)
        self.assertTrue(self.path.read_bytes().startswith(b"\xef\xbb\xbf"))
        with self.path.open(encoding="utf-8-sig", newline="") as f:
            table = list(csv.reader(f))
        table[0] = [self.meta["field_labels"].get(s, s) for s in table[0]]
        with self.path.open("w", encoding="gb18030", newline="") as f:
            csv.writer(f).writerows(table)
        rows, meta = db.load_user_dataset(self.path)
        self.assertEqual(meta["key"], self.meta["key"])
        self.assertEqual(rows, self.rows)

    def test_csv_guard_and_reversible_text(self):
        for bad in ("=SUM(A1)", "+cmd", "-cmd", "@echo", "\tbad", "\rbad", "  ＝cmd", "'=cmd"):
            self.assertEqual(db.safe_csv_cell(bad), "'"+bad)
        for value in (-3.2, "-3.2", "+0.05", "1e-5"):
            self.assertEqual(db.safe_csv_cell(value), value)
        self.rows[0].update(measurement_source='=x,"\nunsafe', field_retention_pct=41)
        db.export_dataset(self.rows, self.meta, self.path)
        self.assertIn("'=x", self.path.read_text(encoding="utf-8-sig"))
        self.assertEqual(db.load_user_dataset(self.path)[0], self.rows)

    def test_import_strict_validation(self):
        for key, value in [("run_id", 2), ("adjuvant_pct", .09), ("contact_angle_deg", 180),
                           ("retention_mg_cm2", "NaN"), ("field_retention_pct", 101)]:
            rows = [dict(self.rows[0], **{key: value}), self.rows[1]]
            db.export_dataset(rows, self.meta, self.path)
            with self.assertRaises(ValueError):
                db.load_user_dataset(self.path)
        self.path.write_text("run_id,run_id\n1,2\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "重复"):
            db.load_user_dataset(self.path)

    def test_estimated_measured_and_forbidden(self):
        rows = db.append_measured_sample(self.rows, self.meta, self.params, measurement={"theta_avg": 53})
        self.assertEqual(len(self.rows), 32)
        self.assertEqual(rows[-1]["run_id"], 33)
        self.assertIn("叶面滞留量", rows[-1]["measurement_source"])
        measured = db.append_measured_sample(self.rows, self.meta, self.params, 55, measured_retention=1.7)
        self.assertEqual(measured[-1]["retention_mg_cm2"], 1.7)
        self.assertNotIn("叶面滞留量", measured[-1]["measurement_source"])
        with self.assertRaisesRegex(ValueError, "TOP_DOWN_FALLBACK"):
            db.append_measured_sample(self.rows, self.meta, self.params, 55,
                                      measurement={"perspective_mode": "TOP_DOWN_FALLBACK"})

    def test_xlsx_missing_dependency(self):
        with patch.dict(sys.modules, {"openpyxl": None}), self.assertRaisesRegex(ImportError, "openpyxl"):
            db.export_dataset(self.rows, self.meta, self.path.with_suffix(".xlsx"), "xlsx")
