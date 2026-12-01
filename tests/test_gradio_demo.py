"""Unit tests for the Gradio Demo module, 15-sample COCO-A showcase pack, and Colab Demo notebook."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from src.demo.gradio_app import (
    DemoRuntime,
    _ensure_clean_runtime_and_orjson,
    _install_orjson_fallback_shim,
    build_baseline_pipeline_html,
    build_proposed_pipeline_html,
    filter_catalog_entries,
    format_sample_choice,
    load_demo_catalog,
    paginate_gallery_entries,
)

ROOT = Path(__file__).resolve().parents[1]


class TestGradioDemo(unittest.TestCase):
    def test_catalog_has_30_curated_samples_across_all_tiers(self):
        catalog = load_demo_catalog()
        self.assertEqual(len(catalog), 30)
        self.assertEqual(len(filter_catalog_entries(catalog, "Nhẹ (< 20%)")), 10)
        self.assertEqual(len(filter_catalog_entries(catalog, "TB (20–50%)")), 10)
        self.assertEqual(len(filter_catalog_entries(catalog, "Nặng (> 50%)")), 10)
        self.assertGreaterEqual(len(filter_catalog_entries(catalog, "★ Slide 17–18")), 6)

        sids = {e["sample_id"] for e in catalog}
        # Slide 17 qualitative showcase samples
        self.assertIn("dev_000000473888_a737_r002", sids)
        self.assertIn("dev_000000143450_a633_r003", sids)
        self.assertIn("train_000000182604_a274_r001", sids)
        # Slide 18 failure analysis samples
        self.assertIn("train_000000173150_a266_r003", sids)
        self.assertIn("train_000000328391_a381_r017", sids)
        self.assertIn("dev_000000137413_a631_r007", sids)

        for entry in catalog:
            sdir = Path(entry["_dir"])
            for req_file in (
                "input.png",
                "visible.png",
                "missing.png",
                "amodal.png",
                "baseline_completion.png",
                "proposed_completion.png",
            ):
                self.assertTrue((sdir / req_file).is_file(), f"Missing {req_file} in {sdir}")

    def test_immediate_input_preview_and_5_step_stream(self):
        rt = DemoRuntime()
        entry = rt.catalog[0]
        inp_pack = rt.load_sample_inputs(entry)

        self.assertEqual(inp_pack["overlay_img"].ndim, 3)
        self.assertEqual(inp_pack["vis_white_crop"].ndim, 3)
        self.assertEqual(inp_pack["mask_map"].ndim, 3)
        self.assertIn(entry["label"], inp_pack["info_html"])
        self.assertIn(f"{entry['height']} × {entry['width']}", inp_pack["info_html"])

        choice = format_sample_choice(entry)
        steps = list(rt.run_comparison_stream(choice, seed=42, live_gpu=False))
        self.assertEqual(len(steps), 6)

        b_img, p_img, slider_pair, metrics_html, explain_html, summary_txt, iter_gallery, log_txt = steps[-1]
        self.assertIsInstance(b_img, np.ndarray)
        self.assertIsInstance(p_img, np.ndarray)
        self.assertEqual(b_img.shape, p_img.shape)
        self.assertEqual(len(slider_pair), 2)

        # Verify all 6 unified metrics & system costs appear in Tab 1
        for expected_metric in (
            "CLIP Score (↑)",
            "LPIPS (↓)",
            "Feature Similarity (↑)",
            "SSIM (↑)",
            "Seam MAE (↓)",
            "Color Hist Sim (↑)",
            "Thời gian suy luận",
            "VRAM đỉnh",
        ):
            self.assertIn(expected_metric, metrics_html)

        # Verify Tab 2 Explainability shows prompts, d_ctx, N_occ, color swatches, and iterations
        self.assertIn("Positive Prompt", explain_html)
        self.assertIn("Negative Prompt", explain_html)
        self.assertIn("#7f7f7f", explain_html)
        self.assertIn(entry["proposed"]["median_hex"], explain_html)
        self.assertTrue(len(summary_txt) > 20)
        self.assertGreaterEqual(len(iter_gallery), 1)

        # Verify Tab 3 Live Log shows all 5 pipeline stages
        for tag in ("[Baseline]", "[Module 1]", "[Module 2-3]", "[Offload]", "[Module 4]", "[Post]", "[Eval]"):
            self.assertIn(tag, log_txt)

        # Verify default live_gpu=True automatically falls back cleanly when GPU/network is unavailable
        import inspect
        sig = inspect.signature(rt.run_comparison_stream)
        self.assertIs(sig.parameters["live_gpu"].default, True)
        fallback_steps = list(rt.run_comparison_stream(choice, seed=42))
        self.assertEqual(len(fallback_steps), 6)
        self.assertIn("[Fallback]", fallback_steps[-1][-1])

    def test_baseline_and_proposed_pipelines_are_strictly_decoupled(self):
        rt = DemoRuntime()
        entry = rt.catalog[0]
        choice = format_sample_choice(entry)

        base_html = build_baseline_pipeline_html(entry["label"], active_step=1, done=False)
        prop_html = build_proposed_pipeline_html(active_step=1, done=False)

        # Baseline card must ONLY show Baseline components and NEVER mention Proposed's 4 modules
        for forbidden in ("RAM++", "CLIP", "GroundingDINO", "GDINO", "SAM", "InstaOrder", "Alpha Blending", "Module 1"):
            self.assertNotIn(forbidden, base_html)
        for expected_base in ("B1", "B2", "B3", "RGB(127, 127, 127)", "SD2 Direct"):
            self.assertIn(expected_base, base_html)

        # Proposed card must show all 4 Open-World modules
        for expected_prop in ("M1", "M2", "M3", "M4", "RAM++", "CLIP", "GroundingDINO", "SAM", "InstaOrder", "Alpha Blending"):
            self.assertIn(expected_prop, prop_html)

        # Progress descriptions in run_baseline_stream vs run_proposed_stream must never cross-contaminate
        base_descs: list[str] = []
        prop_descs: list[str] = []
        b_steps = list(
            rt.run_baseline_stream(choice, seed=42, live_gpu=False, progress=lambda f, desc="": base_descs.append(desc))
        )
        self.assertTrue(b_steps[-1][2]["done"])
        self.assertTrue(all(d.startswith("[Baseline") for d in base_descs))
        for d in base_descs:
            for forbidden in ("Module 1", "RAM++", "CLIP", "GDINO", "SAM", "InstaOrder"):
                self.assertNotIn(forbidden, d)

        p_steps = list(
            rt.run_proposed_stream(choice, seed=42, live_gpu=False, progress=lambda f, desc="": prop_descs.append(desc))
        )
        self.assertTrue(p_steps[-1][3]["done"])
        self.assertTrue(all(d.startswith("[Proposed") for d in prop_descs))

    def test_full_dataset_catalog_loads_all_cocoa_images_and_supports_search_and_pagination(self):
        rt = DemoRuntime(include_full_dataset=True)
        self.assertEqual(rt.curated_count, 30)
        if (ROOT / "cocoa" / "cocoa_annotations.json").is_file() or (ROOT / "kq" / "propose").is_dir():
            self.assertGreaterEqual(len(rt.catalog), 820)
            # Test lazy RLE mask decoding and dynamic kq backup on the last full-dataset sample (#821)
            ext_entry = rt.catalog[-1]
            self.assertFalse(ext_entry.get("is_curated", False))
            ext_inputs = rt.load_sample_inputs(ext_entry)
            self.assertEqual(ext_inputs["input_rgb"].ndim, 3)
            self.assertTrue(ext_inputs["vis_mask"].any())
            self.assertTrue(ext_inputs["occ_mask"].any())

            ext_choice = format_sample_choice(ext_entry)
            ext_steps = list(rt.run_comparison_stream(ext_choice, seed=42, live_gpu=False))
            self.assertGreaterEqual(len(ext_steps), 3)
            self.assertIsInstance(ext_steps[-1][0], np.ndarray)
            self.assertIsInstance(ext_steps[-1][1], np.ndarray)

        curated_only = filter_catalog_entries(rt.catalog, "★ Tuyển chọn (30)")
        self.assertEqual(len(curated_only), 30)
        searched = filter_catalog_entries(rt.catalog, "Tất cả", search_query="sofa")
        self.assertGreaterEqual(len(searched), 1)
        page_items, cur_p, total_p, page_txt = paginate_gallery_entries(rt.catalog, page=1, page_size=30)
        self.assertLessEqual(len(page_items), 30)
        self.assertIn("Trang", page_txt)

    def test_demo_colab_notebook_is_valid_and_compiles(self):
        nb_path = ROOT / "notebooks" / "Amodal_Demo_Gradio_Colab.ipynb"
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 5)
        self.assertIn("ENABLE_LIVE_GPU_MODELS = True", "".join(code_cells[0]["source"]))
        for idx, cell in enumerate(code_cells, start=1):
            src = "".join(cell["source"])
            compile(src, f"demo_nb_cell_{idx}", "exec")

    def test_poisoned_venv_gpu_orjson_is_scrubbed_and_healed(self):
        import sys
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            bad_site = Path(tmp) / ".venv-gpu" / "lib" / "python3.99" / "site-packages"
            bad_orjson = bad_site / "orjson"
            bad_orjson.mkdir(parents=True, exist_ok=True)
            (bad_orjson / "__init__.py").write_text("from .orjson import *\n", encoding="utf-8")

            sys.path.insert(0, str(bad_site))
            sys.modules.pop("orjson", None)
            sys.modules.pop("orjson.orjson", None)

            _ensure_clean_runtime_and_orjson()
            self.assertNotIn(str(bad_site), sys.path)

            import orjson  # type: ignore

            payload = {"arr": np.array([1, 2, 3]), "ok": True}
            raw = orjson.dumps(payload, option=orjson.OPT_SERIALIZE_NUMPY)
            self.assertIsInstance(raw, bytes)
            parsed = orjson.loads(raw)
            self.assertEqual(parsed["arr"], [1, 2, 3])

            # Also verify pure-Python fallback shim directly
            shim = _install_orjson_fallback_shim()
            raw2 = shim.dumps(payload, option=shim.OPT_SERIALIZE_NUMPY | shim.OPT_INDENT_2)
            self.assertIsInstance(raw2, bytes)
            self.assertEqual(shim.loads(raw2)["ok"], True)

    def test_transformers_5_legacy_compat_shim_restores_pruning_helpers(self):
        import sys
        import types
        from src.models.openworld_models import _patch_transformers_legacy_compat

        fake_tf = types.ModuleType("transformers")
        fake_mu = types.ModuleType("transformers.modeling_utils")

        class FakePreTrainedModel:
            pass

        fake_mu.PreTrainedModel = FakePreTrainedModel
        saved_tf = sys.modules.get("transformers")
        saved_mu = sys.modules.get("transformers.modeling_utils")
        saved_pu = sys.modules.pop("transformers.pytorch_utils", None)
        try:
            sys.modules["transformers"] = fake_tf
            sys.modules["transformers.modeling_utils"] = fake_mu
            _patch_transformers_legacy_compat()
            self.assertTrue(hasattr(fake_mu, "apply_chunking_to_forward"))
            self.assertTrue(hasattr(fake_mu, "find_pruneable_heads_and_indices"))
            self.assertTrue(hasattr(fake_mu, "prune_linear_layer"))
            self.assertTrue(hasattr(FakePreTrainedModel, "get_head_mask"))
            self.assertTrue(hasattr(FakePreTrainedModel, "get_extended_attention_mask"))
            self.assertTrue(hasattr(FakePreTrainedModel, "invert_attention_mask"))
        finally:
            if saved_tf is not None:
                sys.modules["transformers"] = saved_tf
            else:
                sys.modules.pop("transformers", None)
            if saved_mu is not None:
                sys.modules["transformers.modeling_utils"] = saved_mu
            else:
                sys.modules.pop("transformers.modeling_utils", None)
            if saved_pu is not None:
                sys.modules["transformers.pytorch_utils"] = saved_pu


if __name__ == "__main__":
    unittest.main()
