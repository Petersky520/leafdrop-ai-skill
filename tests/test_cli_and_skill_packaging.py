import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "leafdrop-ai" / "scripts"))

import ast
import json
import os
import re
import shutil
import subprocess
import tempfile

SKILL = ROOT / "leafdrop-ai"
CLI = SKILL / "scripts" / "leafdrop_cli.py"
INSTALL = ROOT / "install_skill.py"


class CliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.ws = self.dir / "project.json"

    def invoke(self, *args, executable=CLI, error=False, **env):
        result = subprocess.run([sys.executable, str(executable), *map(str, args)], cwd=self.dir, timeout=90,
                                capture_output=True, encoding="utf-8",
                                env={**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1", **env})
        self.assertEqual(result.returncode, 2 if error else 0, (result.stdout[:600], result.stderr))
        answer = json.loads(result.stdout)
        self.assertEqual(answer["ok"], not error)
        if error and executable == CLI:
            self.assertTrue(answer["message"] and answer["error_type"])
        return answer

    def project(self, *args, **opts):
        return self.invoke("--workspace", self.ws, *args, **opts)

    def test_doctor_demo_measure_and_reports(self):
        r = self.invoke("--pretty", "doctor")
        self.assertTrue(r["ready"] and r["dependencies"]["Pillow"])
        self.assertEqual(r["version"], "1.9.0")
        self.assertTrue(r["modules"]["crop_disease"] and r["modules"]["tank_mix"])
        demo = self.invoke("demo", "--preset", "tilted_auto_level", "--measure", "--out-dir", self.dir)
        self.assertAlmostEqual(demo["theta_avg"], 76, delta=.5)
        args = ("measure", "--input", demo["files"][0], "--out-annotated", "result.png",
                "--out-html", "wet.html", "--save-workspace")
        self.assertEqual(self.project(*args)["status"], "preview_required")
        self.assertFalse(self.ws.exists())
        result = self.project(*args, "--confirm")
        self.assertEqual(result["status"], "committed")
        self.assertTrue((self.dir/"result.png").read_bytes().startswith(b"\x89PNG"))
        self.assertIn("data:image/png;base64", (self.dir/"wet.html").read_text(encoding="utf-8"))
        self.project("report", "wetting", "--format", "markdown", "--out", "research.md")
        self.assertIn("theta_avg", (self.dir/"research.md").read_text(encoding="utf-8-sig"))
        self.project("report", "wetting", "--input", demo["files"][0], "--out", "direct.html")
        self.assertGreater((self.dir/"direct.html").stat().st_size, 1000)

    def test_demo_out_dir_does_not_create_skill_subdirectory(self):
        skill = shutil.copytree(SKILL, self.dir / SKILL.name, ignore=shutil.ignore_patterns("__pycache__"))
        out_dir = skill / "demo-output"
        self.assertFalse(out_dir.exists())
        failure = self.invoke("demo", "--preset", "control_hydrophobic", "--out-dir", out_dir,
                              executable=skill / CLI.relative_to(SKILL), error=True)
        self.assertEqual(failure["error_type"], "ValueError")
        self.assertFalse(out_dir.exists())

    def test_demo_out_dir_does_not_create_missing_workspace(self):
        failure = self.project("demo", "--preset", "control_hydrophobic", "--out-dir", self.ws, error=True)
        self.assertEqual(failure["error_type"], "ValueError")
        self.assertFalse(self.ws.exists())

    def test_demo_out_dir_preserves_existing_workspace(self):
        self.project("workspace", "init", "--confirm")
        original = self.ws.read_bytes()
        failure = self.project("demo", "--preset", "control_hydrophobic", "--out-dir", self.ws, error=True)
        self.assertEqual(failure["error_type"], "ValueError")
        self.assertEqual(self.ws.read_bytes(), original)

    def test_measure_rejects_workspace_out_dir_without_dispatch(self):
        import leafdrop_cli

        args = leafdrop_cli.parser().parse_args(["--workspace", str(self.ws), "demo", "--preset",
                                                 "control_hydrophobic", "--out-dir", str(self.ws)])
        with self.assertRaises(ValueError):
            leafdrop_cli.measure(args)
        self.assertFalse(self.ws.exists())

    def test_dataset_round_trip_switch_reset_and_stale(self):
        init = self.project("workspace", "init")
        self.assertEqual(init["revision"], "new")
        self.assertFalse(self.ws.exists())
        self.project("workspace", "init", "--confirm")
        original = self.ws.read_bytes()
        self.project("workspace", "init")
        self.assertEqual(self.ws.read_bytes(), original)
        self.project("--expected-revision", "new", "workspace", "init", "--confirm", error=True)
        self.project("report", "comprehensive", "--out", self.ws, error=True)
        self.assertEqual(self.ws.read_bytes(), original)
        self.assertEqual(len(self.invoke("dataset", "cases")["cases"]), 3)
        groups = self.invoke("dataset", "analyze")["groups"]
        self.assertEqual([g["count"] for g in groups], [32, 30, 28])
        self.assertEqual(self.invoke("dataset", "query", "--adjuvant-key", "NP-10", "--limit", 1)["total"], 4)
        self.project("dataset", "switch-case", "--case", "apple_leaf_microcapsule", "--confirm")
        self.project("dataset", "template", "--out", "template.csv")
        self.project("dataset", "import", "--file", "template.csv", "--confirm")
        self.assertEqual(self.project("dataset", "query")["total"], 1)
        self.project("dataset", "reset", "--confirm")
        self.assertEqual(self.project("dataset", "query")["total"], 30)
        self.project("dataset", "export", "--out", "data.csv")
        self.assertIn("data_disclaimer", (self.dir/"data.csv").read_text(encoding="utf-8-sig"))

    def test_saved_sequence_append_and_top_down_gate(self):
        m = self.project("measure", "--demo", "dynamic_spreading", "--save-workspace", "--confirm")
        summary = self.project("workspace", "overview")["latest_measurement"]
        self.assertNotIn("annotated_png", summary)
        self.assertEqual(summary["frame_count"], 8)
        params = dict(adjuvant_type="apg_0810", adjuvant_pct=.4, oil_phase_pct=7.7, shear_rpm=7700, water_hardness_ppm=100)
        (self.dir/"recipe.json").write_text(json.dumps(params), encoding="utf-8")
        cmd = ("dataset", "append-measurement", "--params-json", "recipe.json")
        self.project(*cmd, "--confirm")
        row = self.project("dataset", "query", "--run-id", "33")["rows"][0]
        self.assertEqual(row["contact_angle_deg"], m["frames"][-1]["theta_avg"])
        self.assertIn("合成演示", row["measurement_source"])
        self.project("report", "comprehensive", "--out", "summary.html")
        self.assertIn("末帧", (self.dir/"summary.html").read_text(encoding="utf-8"))
        self.project("measure", "--demo", "optimized_wetting", "--camera-pitch-deg", "70",
                     "--save-workspace", "--confirm")
        before = self.ws.read_bytes()
        failure = self.project(*cmd, "--angle-deg", "55", "--confirm", error=True)
        self.assertIn("TOP_DOWN_FALLBACK", failure["message"])
        self.assertEqual(self.ws.read_bytes(), before)

    def test_tools_and_saved_analyses(self):
        rec = self.invoke("adjuvants", "recommend", "--replace", "np_10", "--no-silicone", "--top-k", 2)
        self.assertEqual(len(rec["adjuvants"]), 2)
        self.assertEqual(self.invoke("adjuvants", "search", "--keyword", "ＮＰ－１０")["total"], 1)
        opt = self.project("optimize", "--surface", "adjuvant_pct,oil_phase_pct,contact_angle_deg",
                           "--export-csv", "opt.csv", "--save-workspace", "--confirm")
        self.assertEqual(len(opt["surface"]["grid"]), 25)
        self.assertIn("expected_gain", (self.dir/"opt.csv").read_text(encoding="utf-8-sig"))
        back = self.project("backtest", "--n-seeds", "1", "--n-budget", "7", "--include-traces",
                            "--save-workspace", "--confirm")
        self.assertEqual(len(back["traces"]["0"]["LeafDrop MOBO"]), 7)
        self.project("ledger", "--baseline-run-id", "1", error=True)
        ledger = self.project("ledger", "--baseline-retention-pct", "30", "--optimized-retention-pct", "60",
                              "--save-workspace", "--confirm")
        self.assertEqual(ledger["reduction_ratio_pct"], 50)
        self.project("report", "comprehensive", "--out", "summary.html")
        text = (self.dir/"summary.html").read_text(encoding="utf-8")
        for key in ("expected_gain", "LeafDrop MOBO", "total_saved_kg"):
            self.assertIn(key, text)
        update = [{"operation": "update", "run_id": 1, "objectives": {"field_retention_pct": 40}}]
        self.project("dataset", "edit-trials", "--changes-json", json.dumps(update), "--confirm")
        r = self.project("ledger", "--baseline-run-id", "1", "--optimized-retention-pct", "50")
        self.assertAlmostEqual(r["reduction_ratio_pct"], 20)
        self.assertEqual(self.project("workspace", "overview")["cases"][0]["saved_results"], [])

    def test_calibration_and_pair_gate(self):
        self.project("calibrate", "geometric", "--angles", "60", "--tilts", "0,3,-3",
                     "--save-workspace", "--confirm")
        cmd = ("calibrate", "pair-add", "--surface", "test", "--reference-angle-deg", "50",
               "--leafdrop-angle-deg", "49", "--notes", "=cmd")
        self.project(*cmd)
        self.assertEqual(self.project("calibrate", "stats")["count"], 6)
        self.project(*cmd, "--confirm")
        self.project("calibrate", "export-csv", "--out", "pairs.csv")
        self.assertIn("'=cmd", (self.dir/"pairs.csv").read_text(encoding="utf-8-sig"))
        self.project("report", "calibration", "--out", "c.html")
        self.assertIn("Bland–Altman", (self.dir/"c.html").read_text(encoding="utf-8"))
        self.project("calibrate", "pair-edit", "--operation", "delete", "--pair-id", "7", "--confirm")
        self.assertEqual(len(self.project("calibrate", "pairs-list")["pairs"]), 6)

    def test_errors_are_json(self):
        for args in [("measure", "--input", "missing.png"), ("measure", "--fit-method", "invalid"),
                     ("dataset", "reset", "--confirm"), ("optimize", "--batch-size", "0"),
                     ("ledger", "--area-mu", "NaN"), ("backtest", "--n-budget", "33")]:
            self.invoke(*args, error=True)

    def test_install_check_upgrade_remove_and_isolation(self):
        target = self.dir/"local"

        def install(*args, **opts):
            return self.invoke("--json", "--dest", target, *args, executable=INSTALL, **opts)

        install("--dry-run")
        self.assertFalse(target.exists())
        install()
        install("--check")
        self.assertTrue(self.invoke("doctor", executable=target/"scripts"/"leafdrop_cli.py")["ready"])
        self.assertFalse(list(target.rglob("*.pyc")))
        (target/"old.pyc").write_bytes(b"cache")
        install()
        self.assertFalse((target/"old.pyc").exists())
        install("--uninstall")
        self.assertFalse(target.exists())
        install("--check", error=True)
        target.mkdir()
        (target/"project").write_text("preserve", encoding="utf-8")
        install("--uninstall", error=True)
        self.assertTrue((target/"project").exists())

    def test_all_harness_paths_and_workspace_scope(self):
        env = dict(HOME=str(self.dir), USERPROFILE=str(self.dir), CODEX_HOME=str(self.dir/"custom_codex"))
        result = self.invoke("--target", "all", "--dry-run", "--json", executable=INSTALL, **env)
        self.assertEqual(len(result["results"]), 7)
        self.assertIn("custom_codex", next(r["path"] for r in result["results"] if r["target"] == "codex"))
        self.invoke("--scope", "workspace", "--workspace-dir", self.dir, "--json", executable=INSTALL)
        self.assertTrue((self.dir/".agents"/"skills"/"leafdrop-ai"/"SKILL.md").is_file())

    def test_disease_diagnose_search_and_tank_mix(self):
        diag = self.invoke("disease-diagnose", "--demo", "wheat_stripe_rust_demo", "--crop", "wheat",
                           "--roi", "0.15,0.15,0.85,0.85")
        self.assertEqual(diag["primary_key"], "wheat_stripe_rust")
        self.assertGreaterEqual(diag["severity_grade"], 2)
        self.assertFalse(diag["lighting_adjusted"])

        search = self.invoke("disease-search", "--crop", "wheat", "--keyword", "锈")
        self.assertGreaterEqual(search["count"], 1)
        self.assertEqual(search["diseases"][0]["key"], "wheat_stripe_rust")

        mix = self.invoke("tank-mix", "--tank-volume-l", "15", "--formulation-type", "SC",
                          "--dilution-ratio", "1500", "--adjuvant-key", "apg_0810")
        self.assertAlmostEqual(mix["pesticide_amount"], 10.0)
        self.assertEqual(mix["pesticide_unit"], "mL")

        conflict = self.invoke("tank-mix", "--tank-volume-l", "15", "--pesticide-name", "枯草芽孢杆菌",
                               "--formulation-type", "BIO", "--dilution-ratio", "500",
                               "--secondary-agent", "copper_alkaline", "--adjuvant-key", "np_10")
        levels = [a["level"] for a in conflict["alerts"]]
        self.assertGreaterEqual(levels.count("danger"), 2)

    def test_portable_metadata_links_and_imports(self):
        text = (SKILL/"SKILL.md").read_text(encoding="utf-8")
        self.assertLessEqual(len(text.splitlines()), 180)
        head, body = text.split("---\n")[1:3]
        self.assertIn("name: leafdrop-ai", head)
        desc = json.loads(re.search(r"^description: (.+)$", head, re.M)[1])
        self.assertTrue(0 < len(desc) < 1024)
        self.assertNotRegex(desc, "[<>]")
        self.assertIn('version: "1.9.0"', head)
        links = re.findall(r"\]\(([^)]+)\)", body)
        self.assertGreaterEqual(len(links), 3)
        for link in links:
            self.assertTrue((SKILL/link).is_file())
        self.assertIn("allow_implicit_invocation: true", (SKILL/"agents"/"openai.yaml").read_text(encoding="utf-8"))
        forbidden = {"PySide6", "PyQt5", "PyQt6", "tkinter", "matplotlib", "pandas", "sklearn", "scipy", "pytest"}
        for path in SKILL.rglob("*"):
            if not path.is_file() or path.suffix == ".pyc":
                continue
            data = path.read_text(encoding="utf-8")
            self.assertNotRegex(data, r"(?i)[a-z]:[\\/](?:users|agent工作区)[\\/]")
            if path.suffix == ".py":
                tree = ast.parse(data)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
                        modules = {name.split(".")[0] for name in names}
                        self.assertFalse(modules & forbidden)
                        if node in tree.body:
                            self.assertFalse(modules & {"cv2", "openpyxl"})
