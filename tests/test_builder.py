import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image, ImageColor
from streamlit.testing.v1 import AppTest

from app import streamlit_builder as builder, ui_shared as ui
from app.webgl2_voxel import build_webgl2_voxel_html


class BuilderTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.enterContext(patch.object(ui, "PROJECT_ROOT", self.root))

    def test_lookup_and_scan(self):
        rows = []
        for dirname, result in [("a", 12), ("b", 99)]:
            folder = self.root / dirname
            folder.mkdir()
            (folder / "model.raw").write_bytes(bytes(8))
            (folder / "model.phases.raw").write_bytes(bytes(8))
            rows.append({"Basename": f"{dirname}/model", "Seed": result, "chfem_Txx": result})
        pd.DataFrame(rows).to_csv(self.root / "log.csv", index=False)
        self.assertEqual(builder.lookup_csv_row_for_basename("log.csv", "a/model")["chfem_Txx"], 12)
        self.assertIsNone(builder.lookup_csv_row_for_basename("log.csv", "c/model"))
        models = ui.scan_cached_raw_models(self.root, "log.csv")
        self.assertEqual(sorted(models.Seed), [12, 99])
        self.assertEqual(ui._preview_cache_group_key("model_L1.004.phases.raw"), "model")

    def test_image_axes(self):
        grid = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
        for axis, plane in zip("ZYX", (grid[1], grid[:, 1], grid[:, :, 1])):
            img = Image.open(io.BytesIO(ui.slice_png(grid, axis, 1)))
            self.assertEqual(img.size, plane.shape[::-1])
            for (y, x), pid in np.ndenumerate(plane[::-1]):
                self.assertEqual(img.getpixel((x, y)), ImageColor.getrgb(ui.get_phase_color(pid)))

    def test_phase_warning(self):
        for pid in (15, 16):
            html = build_webgl2_voxel_html("", 1, 1, 1, present_phases=[pid],
                selected_phases=[pid], phase_colors={}, phase_labels={}, standalone=True)
            self.assertEqual("Warning: WebGL2 cannot display" in html, pid == 16)

    def test_edits_and_seeds(self):
        q = builder.import_queue_rows_from_df(pd.DataFrame({
            "Recipe": ["r"] * 4, "Stretch_Ratio": [1, 1.2, 1, 1.2], "Seed": [-1, -1, 4, 4]
        }))
        self.assertEqual(q.Seed[0], q.Seed[1])
        self.assertGreaterEqual(q.Seed[0], 0)
        self.assertEqual(q.Seed[2], 4)
        q["Status"] = "Completed"
        new = q.copy()
        new.loc[0, "Recipe"] = "other"
        new.loc[1, "Seed"] = 17
        new.loc[2, "Stretch"] = 1.01
        self.assertEqual(list(builder.edited_rows(q, new).Status), ["Pending"] * 3 + ["Completed"])

    def test_builder_restart_and_eviction(self):
        project = Path(__file__).resolve().parents[1]
        self.enterContext(patch.dict(os.environ, PYTHONPATH=str(project)))
        def start():
            app = AppTest.from_file(str(project / "app/streamlit_builder.py"), default_timeout=90).run()
            self.assertFalse(app.exception)
            return app

        def execute_tab():
            nav = next(b for b in app.segmented_control if b.label == "Navigation")
            nav.set_value(":material/visibility: 2. Execute and preview").run()
            self.assertFalse(app.exception)

        def click(label):
            next(b for b in app.button if b.label == label).click().run()
            self.assertFalse(app.exception)

        app = start()
        app.number_input(key="run_grid_size").set_value(16)
        app.segmented_control(key="builder_solver").set_value("skip")
        app.segmented_control(key="builder_physics_mode").set_value("permeability").run()
        app.number_input(key="sweep_seed_start").set_value(-1)
        app.number_input(key="sweep_s_max").set_value(1.02)
        app.number_input(key="sweep_s_steps").set_value(6)
        click("Generate and append")
        execute_tab()
        click("Run selected step")
        app = start()
        self.assertEqual(app.session_state["recipe_queue"].Status[0], "Completed")
        self.assertEqual(app.number_input(key="run_grid_size").value, 16)
        execute_tab()
        click("Run all pending steps")
        self.assertTrue((app.session_state["recipe_queue"].Status == "Completed").all())
        log = pd.read_csv(self.root / "comparison_results.csv")
        self.assertEqual(log.Seed.nunique(), 1)
        self.assertEqual(log.Basename.nunique(), 6)
        self.assertEqual(float(next(m.value for m in app.metric if m.label == "Filler Vf")[:-1]),
                         round(100 * log.Filler_Frac.iloc[-1], 2))
        ui.enforce_preview_cache_limits(max_bytes=1)
        app.run()
        self.assertTrue((app.session_state["recipe_queue"].Status == "Evicted").all())
        app.text_input(key="run_prop_a").set_value("9.9").run()
        self.assertTrue((app.session_state["recipe_queue"].Status == "Pending").all())
        self.assertEqual(start().text_input(key="run_prop_a").value, "9.9")
