import contextlib
import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


import run_pipeline
import run_recalc
from pipeline.io_csv import structure_metrics_to_csv_fields
from pipeline.model_io import append_result, run_chfem, stretch_token, validate_result


class ModelTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.enterContext(contextlib.chdir(work.name))

    def test_failed_and_incomplete_logs(self):
        Path("old.txt").write_text("previous result")
        cmd = [sys.executable, "-c", "raise SystemExit(1)", "-m", "old.txt"]
        with self.assertRaises(subprocess.CalledProcessError):
            run_chfem(cmd, "thermal")
        cmd[2] = "pass"
        with self.assertRaises(RuntimeError):
            run_chfem(cmd, "thermal")
        self.assertEqual(Path("old.txt").read_text(), "previous result")
        with self.assertRaises(RuntimeError):
            validate_result([1, None, 2], "thermal", "puma")

    def test_partial_metrics(self):
        fields = structure_metrics_to_csv_fields({"mean_sphericity": 0.5, "local_thickness_mean": float("nan")})
        self.assertEqual(fields["Mean_Sphericity"], "0.5000")
        self.assertEqual(fields["Specific_Surface_Area"], "")
        self.assertEqual(fields["Local_Thickness_Mean"], "")

    def test_valid_chfem_log(self):
        matrix = "Homogenized Constitutive Matrix:\n11 0 0\n0 22 0\n0 0 33\n------------\nElapsed time: 1.5"
        cmd = [sys.executable, "-c", f"import sys;open(sys.argv[-1],'w').write({matrix!r})", "-m", "result.txt"]
        result, elapsed = run_chfem(cmd, "thermal")
        self.assertEqual(result[:3], [11, 22, 33])
        self.assertEqual(elapsed, 1.5)
        self.assertEqual(Path("result.txt").read_text(), matrix)

    def test_append_legacy(self):
        Path("log.csv").write_text("B,A\nb,a\n")
        append_result("log.csv", ["A", "B", "Seed"], ["x", "y", 42])
        with open("log.csv") as f:
            self.assertEqual(list(csv.reader(f)), [["B","A","Seed"],["b","a",""],["y","x","42"]])

    def test_permeability_sweep(self):
        self.assertEqual(stretch_token(1.2), "1.20")
        cmd = "run_pipeline --size 16 --bg_type lamellar --solver skip --csv_log log.csv --seed 42 --physics_mode permeability --stretch_ratios 1 1.004 1.008 --recipe sphere:0.05:radius=1:target_phase=B"
        with patch.object(sys, "argv", cmd.split()):
            run_pipeline.main()
        with open("log.csv") as f:
            rows = list(csv.DictReader(f))
            columns = rows[0].keys()
        self.assertEqual(len({r["Basename"] for r in rows}), 3)
        self.assertEqual(rows[0]["Seed"], "42")
        for row in rows:
            row["Specific_Surface_Area"] = "123"
        with open("log.csv", "w") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        mask = Path("model_L1.00.raw")
        original = mask.read_bytes()
        self.assertLessEqual(max(original), 1)
        self.assertGreaterEqual(max(Path("model_L1.00.phases.raw").read_bytes()), 4)
        Path("model_L1.004.phases.raw").unlink()
        cmd = "run_recalc --solver skip --csv_log log.csv --overwrite_props"
        with patch.object(sys, "argv", cmd.split()):
            run_recalc.main()
        with open("log.csv") as f:
            for before, after in zip(rows, csv.DictReader(f), strict=True):
                self.assertEqual(after["Specific_Surface_Area"], "123")
                self.assertEqual(after["N_Filler_Voxels"], before["N_Filler_Voxels"])
                self.assertGreater(int(after["N_Filler_Voxels"]), 0)
        self.assertEqual(original, mask.read_bytes())
