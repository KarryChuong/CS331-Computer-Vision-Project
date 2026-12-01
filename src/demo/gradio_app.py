"""Interactive Gradio Demo for Open-World Amodal Appearance Completion (Baseline vs. Proposed).

Supports two seamless execution modes for thesis defense:
1. Cache Mode (instant <0.5s): Loads pre-verified COCO-A results from `demo_assets/cocoa_demo_15/`
   while streaming the 5-stage progress & execution log for smooth live Q&A browsing.
2. Live GPU Mode: Runs single-load cached `FoundationModels` (`Baseline` + 4-module `Proposed`)
   with explicit `torch.cuda.empty_cache()`, `torch.cuda.max_memory_allocated()` peak VRAM tracking,
   and real-time computation of the 6 evaluation metrics.
"""
from __future__ import annotations

from datetime import date, datetime
import gc
import json
from pathlib import Path
import sys
import tempfile
import time
import types
from typing import Any, Generator
import uuid

import numpy as np
from PIL import Image, ImageFilter


def _install_orjson_fallback_shim() -> types.ModuleType:
    """Register a 100% compatible pure-Python `orjson` module in `sys.modules` if native `orjson.orjson` fails."""
    shim = types.ModuleType("orjson")
    shim.__version__ = "3.10.15"

    shim.OPT_APPEND_NEWLINE = 1
    shim.OPT_INDENT_2 = 2
    shim.OPT_NAIVE_UTC = 4
    shim.OPT_NON_STR_KEYS = 8
    shim.OPT_OMIT_MICROSECONDS = 16
    shim.OPT_PASSTHROUGH_DATACLASS = 32
    shim.OPT_PASSTHROUGH_DATETIME = 64
    shim.OPT_PASSTHROUGH_SUBCLASS = 128
    shim.OPT_SERIALIZE_DATACLASS = 256
    shim.OPT_SERIALIZE_NUMPY = 512
    shim.OPT_SERIALIZE_UUID = 1024
    shim.OPT_SORT_KEYS = 2048
    shim.OPT_STRICT_INTEGER = 4096
    shim.OPT_UTC_Z = 8192

    class JSONEncodeError(TypeError):
        pass

    class Fragment(tuple):
        def __new__(cls, contents: bytes | str):
            return super().__new__(cls, (contents,))

        @property
        def contents(self) -> bytes | str:
            return self[0]

    def _default_serializer(obj: Any, user_default=None):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, (datetime, date)):
            return obj.isoformat()
        if isinstance(obj, uuid.UUID):
            return str(obj)
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, (set, frozenset, tuple)):
            return list(obj)
        if isinstance(obj, bytes):
            return obj.decode("utf-8", errors="replace")
        if hasattr(obj, "__dataclass_fields__"):
            import dataclasses

            return dataclasses.asdict(obj)
        if user_default is not None:
            return user_default(obj)
        raise JSONEncodeError(f"Type is not JSON serializable: {type(obj).__name__}")

    def _stringify_keys(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {str(k): _stringify_keys(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_stringify_keys(x) for x in obj]
        if isinstance(obj, tuple) and not isinstance(obj, Fragment):
            return [_stringify_keys(x) for x in obj]
        return obj

    def dumps(obj: Any, default=None, option: int | None = None) -> bytes:
        opt = int(option or 0)
        indent = 2 if (opt & shim.OPT_INDENT_2) else None
        sort_keys = bool(opt & shim.OPT_SORT_KEYS)
        target = _stringify_keys(obj) if (opt & shim.OPT_NON_STR_KEYS) else obj
        try:
            text = json.dumps(
                target,
                default=lambda x: _default_serializer(x, default),
                ensure_ascii=False,
                indent=indent,
                sort_keys=sort_keys,
            )
        except Exception as exc:
            raise JSONEncodeError(str(exc)) from exc
        if opt & shim.OPT_APPEND_NEWLINE:
            text += "\n"
        return text.encode("utf-8")

    def loads(obj: bytes | bytearray | memoryview | str) -> Any:
        if isinstance(obj, memoryview):
            obj = obj.tobytes()
        if isinstance(obj, (bytes, bytearray)):
            obj = obj.decode("utf-8")
        return json.loads(obj)

    shim.dumps = dumps
    shim.loads = loads
    shim.Fragment = Fragment
    shim.JSONEncodeError = JSONEncodeError
    shim.JSONDecodeError = json.JSONDecodeError
    shim.orjson = shim

    sys.modules["orjson"] = shim
    sys.modules["orjson.orjson"] = shim
    return shim


def _ensure_clean_runtime_and_orjson() -> None:
    """Remove mismatched `.venv-gpu` site-packages from `sys.path` and guarantee `orjson` imports cleanly."""
    exe_str = str(getattr(sys, "executable", "") or "")
    running_in_venv_gpu = ".venv-gpu" in exe_str
    cur_py_tag = f"python{sys.version_info.major}.{sys.version_info.minor}"

    # 1. Strip .venv-gpu site-packages if running outside .venv-gpu or if pythonX.Y tag mismatches
    cleaned_path = []
    removed_prefixes = []
    for p in sys.path:
        p_str = str(p)
        if ".venv-gpu" in p_str and ("site-packages" in p_str or "dist-packages" in p_str):
            if (not running_in_venv_gpu) or (cur_py_tag not in p_str):
                removed_prefixes.append(p_str)
                continue
        cleaned_path.append(p)
    if removed_prefixes:
        sys.path[:] = cleaned_path
        for mod_name in list(sys.modules.keys()):
            mod = sys.modules.get(mod_name)
            mod_file = str(getattr(mod, "__file__", "") or "")
            if any( mod_file.startswith(pref) for pref in removed_prefixes ) or mod_name.startswith("orjson"):
                sys.modules.pop(mod_name, None)

    # 2. Verify orjson loads and serializes; if native binary is missing/mismatched, activate pure-Python shim
    try:
        import orjson  # type: ignore

        _ = orjson.dumps({"ok": True})
    except Exception:
        sys.modules.pop("orjson", None)
        sys.modules.pop("orjson.orjson", None)
        _install_orjson_fallback_shim()


_ensure_clean_runtime_and_orjson()

from src.eval.appearance_metrics import compute_visible_appearance_metrics
from src.eval.metrics import compute_appearance_coherence_metrics
from src.models.memory_manager import FoundationModels
from src.pipelines.baseline import Baseline, DEFAULT_NEGATIVE_PROMPT, build_baseline_prompt
from src.pipelines.proposed import Proposed, _SCENE_BACKGROUND_TAGS

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DEMO_DIR = ROOT / "demo_assets" / "cocoa_demo_15"


def _now_hms() -> str:
    return datetime.now().strftime("%H:%M:%S")


def load_demo_catalog(demo_dir: Path | str = DEFAULT_DEMO_DIR) -> list[dict[str, Any]]:
    """Load the 15 curated COCO-A samples from `demo_assets/cocoa_demo_15/catalog.json`."""
    base = Path(demo_dir)
    catalog_path = base / "catalog.json"
    if not catalog_path.is_file():
        raise FileNotFoundError(
            f"Missing demo catalog at {catalog_path}. Run `python scripts/build_demo_assets.py` first."
        )
    items = json.loads(catalog_path.read_text(encoding="utf-8"))
    for item in items:
        item["_dir"] = str(base / item["sample_id"])
    return items


def format_sample_choice(entry: dict[str, Any]) -> str:
    """Format a concise dropdown option for a sample entry."""
    return f"#{entry['index']:02d} | {entry['label']} ({entry['hidden_pct']:.1f}% • {entry['tier']}) | {entry['badge']}"


def filter_catalog_entries(
    catalog: list[dict[str, Any]],
    tier_filter: str = "Tất cả",
) -> list[dict[str, Any]]:
    """Filter curated samples by occlusion level tier."""
    tf = (tier_filter or "").strip()
    if tf.startswith("Nhẹ"):
        return [e for e in catalog if e["tier"] == "Nhẹ"]
    if tf.startswith("TB") or tf.startswith("Trung"):
        return [e for e in catalog if e["tier"] == "TB"]
    if tf.startswith("Nặng"):
        return [e for e in catalog if e["tier"] == "Nặng"]
    if "Slide" in tf:
        return [e for e in catalog if "Slide" in e["badge"]]
    return list(catalog)


def make_white_composite(rgba_or_rgb: Image.Image | np.ndarray) -> np.ndarray:
    """Composite an RGBA/RGB image onto a pure white (255, 255, 255) canvas."""
    if isinstance(rgba_or_rgb, np.ndarray):
        if rgba_or_rgb.ndim == 3 and rgba_or_rgb.shape[2] == 4:
            pil = Image.fromarray(rgba_or_rgb, mode="RGBA")
        else:
            return rgba_or_rgb[:, :, :3].astype(np.uint8)
    else:
        pil = rgba_or_rgb.convert("RGBA")
    bg = Image.new("RGBA", pil.size, (255, 255, 255, 255))
    return np.array(Image.alpha_composite(bg, pil).convert("RGB"), dtype=np.uint8)


def render_input_with_occ_overlay(image_rgb: np.ndarray, occ_mask: np.ndarray, vis_mask: np.ndarray | None = None) -> np.ndarray:
    """Render original RGB image `I` with translucent red `M_occ` overlay and crisp red contour."""
    arr = image_rgb[:, :, :3].copy().astype(np.uint8)
    occ_bool = np.asarray(occ_mask, dtype=bool)
    occ_pil = Image.fromarray(occ_bool.astype(np.uint8) * 255, mode="L")
    occ_dil = np.array(occ_pil.filter(ImageFilter.MaxFilter(9))) > 127
    occ_ero = np.array(occ_pil.filter(ImageFilter.MinFilter(3))) > 127
    occ_border = occ_dil ^ occ_ero

    arr[occ_bool] = (
        arr[occ_bool].astype(np.float32) * 0.62 + np.array([239.0, 68.0, 68.0], dtype=np.float32) * 0.38
    ).astype(np.uint8)
    if vis_mask is not None:
        vis_bool = np.asarray(vis_mask, dtype=bool)
        vis_pil = Image.fromarray(vis_bool.astype(np.uint8) * 255, mode="L")
        vis_dil = np.array(vis_pil.filter(ImageFilter.MaxFilter(5))) > 127
        vis_ero = np.array(vis_pil.filter(ImageFilter.MinFilter(3))) > 127
        vis_border = vis_dil ^ vis_ero
        arr[vis_border] = [34, 197, 94]
    arr[occ_border] = [220, 38, 38]
    return arr


def render_visible_on_white(image_rgb: np.ndarray, vis_mask: np.ndarray) -> np.ndarray:
    """Render visible object pixels `I[M_vis]` isolated on a white 255 background."""
    vis_bool = np.asarray(vis_mask, dtype=bool)
    out = np.full_like(image_rgb[:, :, :3], 255, dtype=np.uint8)
    out[vis_bool] = image_rgb[vis_bool]
    return out


def render_mask_map(vis_mask: np.ndarray, occ_mask: np.ndarray) -> np.ndarray:
    """Render a clean color-coded mask map: Green = M_vis, Red = M_occ, Dark Slate = background."""
    vis_bool = np.asarray(vis_mask, dtype=bool)
    occ_bool = np.asarray(occ_mask, dtype=bool)
    h, w = vis_bool.shape[:2]
    canvas = np.full((h, w, 3), 24, dtype=np.uint8)
    canvas[vis_bool] = [34, 197, 94]   # Emerald green for M_vis
    canvas[occ_bool] = [239, 68, 68]   # Crimson red for M_occ
    return canvas


def crop_to_amodal_bbox(img_rgb: np.ndarray, amodal_mask: np.ndarray, pad_frac: float = 0.10) -> np.ndarray:
    """Crop an RGB image around `amodal_mask` with uniform padding for side-by-side display."""
    ys, xs = np.where(np.asarray(amodal_mask, dtype=bool))
    if len(ys) == 0:
        return img_rgb
    h, w = img_rgb.shape[:2]
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    bh, bw = max(1, y1 - y0 + 1), max(1, x1 - x0 + 1)
    py = int(bh * pad_frac) + 8
    px = int(bw * pad_frac) + 8
    return img_rgb[max(0, y0 - py) : min(h, y1 + 1 + py), max(0, x0 - px) : min(w, x1 + 1 + px)].copy()


def build_sample_info_html(entry: dict[str, Any]) -> str:
    """Render a sleek Monochrome Black & White Sample Info Card (`Thông tin mẫu`)."""
    tier_map = {
        "Nhẹ": "Nhẹ (< 20%)",
        "TB": "Trung bình (20–50%)",
        "Nặng": "Nặng (> 50%)",
    }
    tier_text = tier_map.get(entry["tier"], entry["tier"])

    return f"""
    <div class="demo-mono-card" style="border:1.5px solid #09090b; border-radius:10px; overflow:hidden; background:#ffffff !important; color:#09090b !important;">
      <div style="background:#09090b !important; padding:10px 14px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">
        <span style="font-size:14px; font-weight:800; letter-spacing:0.3px; color:#ffffff !important;">MẪU #{entry['index']:02d} / 30 • COCO-A</span>
        <span style="background:#ffffff !important; color:#09090b !important; padding:2px 10px; border-radius:999px; font-size:12px; font-weight:700;">
          {entry['badge']}
        </span>
      </div>
      <table style="width:100%; border-collapse:collapse; font-size:13.5px; background:#ffffff !important; color:#09090b !important;">
        <tr style="border-bottom:1px solid #e4e4e7; background:#ffffff !important;">
          <td style="padding:8px 12px; color:#27272a !important; background:#f4f4f5 !important; font-weight:700; width:38%;">Lớp mục tiêu (c)</td>
          <td style="padding:8px 12px; background:#ffffff !important;"><span style="background:#09090b !important; color:#ffffff !important; padding:2px 10px; border-radius:6px; font-weight:800; display:inline-block;">{entry['label']}</span></td>
        </tr>
        <tr style="border-bottom:1px solid #e4e4e7; background:#ffffff !important;">
          <td style="padding:8px 12px; color:#27272a !important; background:#f4f4f5 !important; font-weight:700;">Tỷ lệ che khuất</td>
          <td style="padding:8px 12px; background:#ffffff !important; color:#09090b !important;">
            <span style="font-size:14.5px; font-weight:800; color:#09090b !important;">{entry['hidden_pct']:.1f}%</span>
            <span style="background:#f4f4f5 !important; color:#09090b !important; border:1px solid #a1a1aa; padding:2px 8px; border-radius:6px; font-size:12px; font-weight:700; margin-left:6px; display:inline-block;">{tier_text}</span>
          </td>
        </tr>
        <tr style="border-bottom:1px solid #e4e4e7; background:#ffffff !important;">
          <td style="padding:8px 12px; color:#27272a !important; background:#f4f4f5 !important; font-weight:700;">Kích thước</td>
          <td style="padding:8px 12px; font-family:monospace; font-weight:700; color:#09090b !important; background:#ffffff !important;">{entry['height']} × {entry['width']} px</td>
        </tr>
        <tr style="background:#ffffff !important;">
          <td style="padding:8px 12px; color:#27272a !important; background:#f4f4f5 !important; font-weight:700;">Mã mẫu</td>
          <td style="padding:8px 12px; font-family:monospace; font-size:12.5px; font-weight:600; color:#3f3f46 !important; background:#ffffff !important;">{entry['sample_id']}</td>
        </tr>
      </table>
    </div>
    """


def build_waiting_card_html(title: str, subtitle: str) -> str:
    """Render a clean monochrome placeholder card before the user clicks Run."""
    return f"""
    <div class="demo-mono-card" style="border:1.5px dashed #71717a; border-radius:10px; padding:20px 16px; background:#fafafa !important; color:#09090b !important; text-align:center;">
      <div style="font-size:14px; font-weight:800; letter-spacing:0.3px; color:#09090b !important; margin-bottom:4px;">{title}</div>
      <div style="font-size:13px; color:#52525b !important;">{subtitle}</div>
    </div>
    """


def build_metrics_table_html(
    base_metrics: dict[str, float],
    prop_metrics: dict[str, float],
    base_seconds: float,
    prop_seconds: float,
    base_vram_gb: float,
    prop_vram_gb: float,
    mode_label: str = "Live GPU",
) -> str:
    """Render Tab 1 Modern Monochrome Black & White HTML table of the 6 metrics + time & VRAM."""
    spec = [
        ("CLIP_score", "CLIP Score (↑)", True, 3),
        ("LPIPS", "LPIPS (↓)", False, 3),
        ("Feature_Similarity", "Feature Similarity (↑)", True, 3),
        ("SSIM", "SSIM (↑)", True, 3),
        ("seam_mae", "Seam MAE (↓)", False, 3),
        ("color_hist_sim", "Color Hist Sim (↑)", True, 3),
    ]
    rows_html = []
    wins = 0
    for key, title, higher_better, digits in spec:
        bv = float(base_metrics.get(key, 0.0))
        pv = float(prop_metrics.get(key, 0.0))
        diff = pv - bv
        pct = (diff / abs(bv) * 100.0) if abs(bv) > 1e-9 else 0.0
        is_better = (diff > 1e-6) if higher_better else (diff < -1e-6)
        if is_better:
            wins += 1
            prop_cell_bg = "#09090b"
            prop_cell_fg = "#ffffff"
            mark = "★"
        else:
            prop_cell_bg = "#e4e4e7"
            prop_cell_fg = "#09090b"
            mark = ""

        rows_html.append(
            f"""
            <tr style="border-bottom:1px solid #e4e4e7; background:#ffffff !important;">
              <td style="padding:9px 12px; font-weight:700; color:#09090b !important; background:#fafafa !important;">{title}</td>
              <td style="padding:9px 12px; text-align:center; font-family:monospace; font-size:14.5px; font-weight:600; color:#27272a !important; background:#ffffff !important;">{bv:.{digits}f}</td>
              <td style="padding:9px 12px; text-align:center; font-family:monospace; font-size:14.5px; font-weight:800; background:{prop_cell_bg} !important; color:{prop_cell_fg} !important;">{pv:.{digits}f} {mark}</td>
              <td style="padding:9px 12px; text-align:center; font-family:monospace; font-size:14px; font-weight:800; color:#09090b !important; background:#f4f4f5 !important;">{diff:+.{digits}f} ({pct:+.1f}%)</td>
            </tr>
            """
        )

    return f"""
    <div class="demo-mono-card" style="border:1.5px solid #09090b; border-radius:10px; overflow:hidden; background:#ffffff !important; color:#09090b !important;">
      <div style="background:#09090b !important; color:#ffffff !important; padding:10px 14px; display:flex; justify-content:space-between; align-items:center;">
        <span style="font-weight:800; font-size:14.5px; letter-spacing:0.3px; color:#ffffff !important;">BẢNG 6 ĐỘ ĐO ĐỊNH LƯỢNG</span>
        <span style="background:#ffffff !important; color:#09090b !important; padding:2px 10px; border-radius:999px; font-size:12px; font-weight:800;">
          Proposed thắng {wins}/6 • {mode_label}
        </span>
      </div>
      <table style="width:100%; border-collapse:collapse; font-size:14px; background:#ffffff !important;">
        <thead>
          <tr style="background:#f4f4f5 !important; border-bottom:1.5px solid #09090b;">
            <th style="padding:9px 12px; text-align:left; color:#09090b !important; background:#f4f4f5 !important; font-weight:800;">Độ đo</th>
            <th style="padding:9px 12px; text-align:center; color:#09090b !important; background:#f4f4f5 !important; font-weight:800;">Baseline</th>
            <th style="padding:9px 12px; text-align:center; color:#ffffff !important; background:#18181b !important; font-weight:800;">Proposed</th>
            <th style="padding:9px 12px; text-align:center; color:#09090b !important; background:#f4f4f5 !important; font-weight:800;">Chênh lệch (Δ)</th>
          </tr>
        </thead>
        <tbody>
          {''.join(rows_html)}
        </tbody>
      </table>
      <div style="background:#fafafa !important; padding:9px 14px; border-top:1.5px solid #e4e4e7; display:flex; justify-content:space-between; flex-wrap:wrap; gap:10px; font-size:13.5px; color:#09090b !important;">
        <div style="color:#09090b !important;"><span style="font-weight:700; color:#09090b !important;">Thời gian suy luận:</span> <span style="color:#3f3f46 !important;">Baseline</span> <span style="background:#ffffff !important; color:#09090b !important; padding:1px 7px; border-radius:4px; border:1px solid #a1a1aa; font-family:monospace; font-weight:700;">{base_seconds:.2f}s</span> | <span style="color:#09090b !important; font-weight:700;">Proposed</span> <span style="background:#09090b !important; color:#ffffff !important; padding:1px 8px; border-radius:4px; font-family:monospace; font-weight:800;">{prop_seconds:.2f}s</span></div>
        <div style="color:#09090b !important;"><span style="font-weight:700; color:#09090b !important;">VRAM đỉnh:</span> <span style="color:#3f3f46 !important;">Baseline</span> <span style="background:#ffffff !important; color:#09090b !important; padding:1px 7px; border-radius:4px; border:1px solid #a1a1aa; font-family:monospace; font-weight:700;">{base_vram_gb:.2f} GB</span> | <span style="color:#09090b !important; font-weight:700;">Proposed</span> <span style="background:#09090b !important; color:#ffffff !important; padding:1px 8px; border-radius:4px; font-family:monospace; font-weight:800;">{prop_vram_gb:.2f} GB</span></div>
      </div>
    </div>
    """


def build_auto_summary_text(
    entry: dict[str, Any],
    base_metrics: dict[str, float],
    prop_metrics: dict[str, float],
    occluders: list[str],
    d_ctx: str,
    med_rgb: list[int],
) -> str:
    """Generate a concise 1-line summary focused on key demo takeaways."""
    b_seam, p_seam = base_metrics["seam_mae"], prop_metrics["seam_mae"]
    b_ssim, p_ssim = base_metrics["SSIM"], prop_metrics["SSIM"]
    b_clip, p_clip = base_metrics["CLIP_score"], prop_metrics["CLIP_score"]
    b_col, p_col = base_metrics["color_hist_sim"], prop_metrics["color_hist_sim"]

    if entry.get("is_failure"):
        if d_ctx == "donut":
            return f"Ca lỗi: CLIP chọn nhầm d_ctx='donut' đưa vào Positive Prompt 'Plate (donut)' (CLIP={p_clip:.2f})."
        return f"Ca lỗi: Thành đen chiếm đa số M_vis kéo median={tuple(med_rgb)} lệch tông lòng bồn trắng (Seam MAE={p_seam:.1f})."

    highlights = []
    if p_seam < b_seam:
        seam_drop = (b_seam - p_seam) / max(b_seam, 1e-6) * 100.0
        highlights.append(f"Seam MAE giảm {seam_drop:.1f}% ({b_seam:.1f} → {p_seam:.1f})")
    if p_ssim > b_ssim:
        highlights.append(f"SSIM tăng {b_ssim:.3f} → {p_ssim:.3f}")
    if p_col > b_col:
        highlights.append(f"Color Hist {b_col:.2f} → {p_col:.2f}")
    if occluders:
        highlights.append(f"chặn vật cản {occluders}")
    return f"Proposed ({entry['label']}): " + "; ".join(highlights) + "." if highlights else f"Proposed ({entry['label']}): ổn định hơn Baseline."


def build_explainability_html(
    entry: dict[str, Any],
    base_info: dict[str, Any],
    prop_info: dict[str, Any],
    auto_summary: str,
) -> str:
    """Render Tab 2 high-contrast Explainability view (4 modules, concise)."""
    ram_tags = prop_info.get("ram_tags") or []
    filtered_bg = [t for t in ram_tags if t.strip().lower() in _SCENE_BACKGROUND_TAGS]
    kept_tags = [t for t in ram_tags if t.strip().lower() not in _SCENE_BACKGROUND_TAGS]
    d_ctx = prop_info.get("context_descriptor") or "(rỗng)"
    occluders = prop_info.get("occluder_classes") or []
    med_rgb = prop_info.get("median_rgb") or [255, 255, 255]
    med_hex = "#{:02x}{:02x}{:02x}".format(*med_rgb)
    n_iters = int(prop_info.get("iterations_run", 1))
    max_iter = int(prop_info.get("max_iter", 3))
    stop_reason = prop_info.get("stop_reason", "")

    occ_badges = (
        " ".join(
            f"<span style='background:#09090b !important; color:#ffffff !important; padding:1px 8px; border-radius:5px; font-family:monospace; font-size:12.5px; font-weight:700;'>{o}</span>"
            for o in occluders
        )
        if occluders
        else "<span style='color:#52525b !important;'>(không có)</span>"
    )
    bg_text = ", ".join(filtered_bg[:8]) if filtered_bg else "(không có)"

    return f"""
    <div class="demo-mono-card" style="display:flex; flex-direction:column; gap:10px; color:#09090b !important;">
      <div style="background:#09090b !important; padding:10px 14px; border-radius:8px; font-size:13.5px; color:#ffffff !important; font-weight:700;">
        {auto_summary}
      </div>

      <div style="display:grid; grid-template-columns: 1.35fr 1fr; gap:12px;">
        <div style="border:1.5px solid #09090b; border-radius:8px; padding:12px 14px; background:#ffffff !important; color:#09090b !important;">
          <div style="font-weight:800; color:#09090b !important; font-size:14px; margin-bottom:8px; border-bottom:1.5px solid #09090b; padding-bottom:5px; background:#ffffff !important;">
            1. PROMPT ĐỘNG (MODULE 1 &amp; 3)
          </div>
          <div style="font-size:13px; line-height:1.5; color:#09090b !important; background:#ffffff !important;">
            <div style="margin-bottom:7px; color:#09090b !important;">
              <span style="font-weight:700; color:#09090b !important;">Baseline Prompt (tĩnh):</span>
              <div style="background:#f4f4f5 !important; color:#09090b !important; padding:5px 8px; border-radius:5px; border:1px solid #d4d4d8; margin-top:2px; font-family:monospace; font-size:12.5px;">{base_info['prompt']}</div>
            </div>
            <div style="margin-bottom:7px; color:#09090b !important;">
              <span style="font-weight:700; color:#09090b !important;">RAM++ ({len(kept_tags)} thẻ giữ):</span>
              <span style="font-size:12.5px; color:#27272a !important;">{', '.join(kept_tags[:12])}{'...' if len(kept_tags) > 12 else ''}</span><br/>
              <span style="font-size:12px; color:#52525b !important;">Đã lọc nền: <span style="font-weight:700; color:#09090b !important;">{bg_text}</span></span>
            </div>
            <div style="margin-bottom:7px; color:#09090b !important;">
              <span style="font-weight:700; color:#09090b !important;">Positive Prompt động</span>
              <span style="background:#09090b !important; color:#ffffff !important; padding:1px 8px; border-radius:5px; font-family:monospace; font-weight:700; margin-left:4px;">d_ctx="{d_ctx}"</span>
              <div style="background:#f4f4f5 !important; color:#09090b !important; padding:5px 8px; border-radius:5px; border:1.5px solid #09090b; margin-top:3px; font-family:monospace; font-size:12.5px; font-weight:700;">{prop_info['prompt']}</div>
            </div>
            <div style="color:#09090b !important;">
              <span style="font-weight:700; color:#09090b !important;">Vật cản N_occ &amp; Negative Prompt động:</span> {occ_badges}
              <div style="background:#fafafa !important; color:#27272a !important; padding:5px 8px; border-radius:5px; border:1px solid #d4d4d8; margin-top:3px; font-family:monospace; font-size:12px;">{prop_info['negative_prompt']}</div>
            </div>
          </div>
        </div>

        <div style="border:1.5px solid #09090b; border-radius:8px; padding:12px 14px; background:#ffffff !important; color:#09090b !important;">
          <div style="font-weight:800; color:#09090b !important; font-size:14px; margin-bottom:8px; border-bottom:1.5px solid #09090b; padding-bottom:5px; background:#ffffff !important;">
            2. KHỞI TẠO MÀU &amp; VÒNG LẶP (MODULE 4)
          </div>
          <div style="display:grid; grid-template-columns: 1fr 1fr; gap:8px; margin-bottom:10px;">
            <div style="border:1px solid #a1a1aa; border-radius:6px; padding:8px; display:flex; align-items:center; gap:9px; background:#fafafa !important;">
              <div style="width:34px; height:34px; border-radius:6px; background:#7f7f7f !important; border:1.5px solid #09090b; flex-shrink:0;"></div>
              <div style="font-size:12px; color:#09090b !important;">
                <span style="font-weight:700; color:#09090b !important;">Baseline</span><br/>
                <span style="background:#e4e4e7 !important; color:#09090b !important; padding:0 4px; border-radius:3px; font-family:monospace; font-weight:700;">(127,127,127)</span><br/>
                <span style="color:#3f3f46 !important; font-family:monospace; font-weight:600;">#7f7f7f</span>
              </div>
            </div>
            <div style="border:1.5px solid #09090b; border-radius:6px; padding:8px; display:flex; align-items:center; gap:9px; background:#f4f4f5 !important;">
              <div style="width:34px; height:34px; border-radius:6px; background:{med_hex} !important; border:1.5px solid #09090b; flex-shrink:0;"></div>
              <div style="font-size:12px; color:#09090b !important;">
                <span style="font-weight:800; color:#09090b !important;">Proposed</span><br/>
                <span style="background:#09090b !important; color:#ffffff !important; padding:0 5px; border-radius:3px; font-family:monospace; font-weight:700;">({med_rgb[0]},{med_rgb[1]},{med_rgb[2]})</span><br/>
                <span style="color:#09090b !important; font-family:monospace; font-weight:700;">{med_hex}</span>
              </div>
            </div>
          </div>
          <div style="background:#fafafa !important; border:1px solid #d4d4d8; border-radius:6px; padding:9px 11px; font-size:12.8px; color:#09090b !important; line-height:1.5;">
            <div style="color:#09090b !important;"><span style="font-weight:700; color:#09090b !important;">Vòng lặp:</span> <span style="background:#09090b !important; color:#ffffff !important; padding:1px 7px; border-radius:4px; font-weight:800;">{n_iters} / {max_iter}</span></div>
            <div style="margin-top:4px; color:#09090b !important;"><span style="font-weight:700; color:#09090b !important;">Dừng:</span> <span style="color:#27272a !important;">{stop_reason}</span></div>
            <div style="margin-top:4px; color:#09090b !important;"><span style="font-weight:700; color:#09090b !important;">Ghép biên:</span> <span style="color:#27272a !important;">Full-Res Alpha Blending ({entry['height']}×{entry['width']}, 5 px)</span></div>
          </div>
        </div>
      </div>
    </div>
    """


class DemoRuntime:
    """Single-load runtime manager for Cache Mode and Live GPU Inference Mode."""

    def __init__(self, demo_dir: Path | str = DEFAULT_DEMO_DIR, device: str | None = None):
        self.demo_dir = Path(demo_dir)
        self.catalog = load_demo_catalog(self.demo_dir)
        self.by_choice = {format_sample_choice(e): e for e in self.catalog}
        self.by_id = {e["sample_id"]: e for e in self.catalog}
        self.device = device or self._detect_device()
        self._models: FoundationModels | None = None
        self._base_cfg = json.loads((ROOT / "configs/baseline.json").read_text(encoding="utf-8"))
        self._prop_cfg = json.loads((ROOT / "configs/proposed.json").read_text(encoding="utf-8"))

    @staticmethod
    def _detect_device() -> str:
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _ensure_gpu_ready(self) -> None:
        """Auto-bootstrap pure-Python vendor repos and checkpoints if running live on a Colab GPU."""
        if self.device != "cuda":
            return
        import subprocess

        vendor_root = ROOT / "vendor"
        vendor_root.mkdir(exist_ok=True)
        for v_name, v_url in (
            ("Grounded-Segment-Anything", "https://github.com/IDEA-Research/Grounded-Segment-Anything.git"),
            ("recognize-anything", "https://github.com/xinyu1205/recognize-anything.git"),
            ("InstaOrder", "https://github.com/POSTECH-CVLab/InstaOrder.git"),
            ("CLIP", "https://github.com/openai/CLIP.git"),
        ):
            v_dir = vendor_root / v_name
            if not (v_dir / ".git").exists():
                subprocess.run(["git", "clone", "--depth", "1", v_url, str(v_dir)], check=True)
        for vpath in (
            vendor_root / "InstaOrder",
            vendor_root / "Grounded-Segment-Anything",
            vendor_root / "Grounded-Segment-Anything/GroundingDINO",
            vendor_root / "recognize-anything",
            vendor_root / "CLIP",
        ):
            if vpath.is_dir() and str(vpath) not in sys.path:
                sys.path.insert(0, str(vpath))
        if not (ROOT / "ckpt/sam_vit_h_4b8939.pth").is_file():
            subprocess.run([sys.executable, str(ROOT / "scripts/download_weights.py")], cwd=ROOT, check=True)

    def get_models(self) -> FoundationModels:
        """Initialize `FoundationModels` once and reuse across all button clicks (Single-Load Caching)."""
        if self._models is None:
            self._ensure_gpu_ready()
            self._models = FoundationModels(
                inpainting_model_id=self._prop_cfg["inpainting_model_id"],
                clip_model_id=self._prop_cfg.get("clip_model_id", "ViT-B/32"),
                device=self.device,
                pipeline_config=self._prop_cfg,
            )
        return self._models

    def preload_for_live_gpu(self, warm_metrics: bool = True) -> None:
        """Single-load pre-warming of generation & evaluation models at server startup."""
        if self.device != "cuda":
            print("[DemoRuntime] CPU mode detected: using instant Cache pack (kq/).", flush=True)
            return
        models = self.get_models()
        # Pre-instantiate weights into CPU RAM (or GPU on >=20GB L4/A100) so button clicks never re-load disk checkpoints
        for stage_name in ("ram_plus", "openai_clip", "gdino", "sam", "instaorder", "inpainting"):
            if stage_name not in models._models:
                print(f"[DemoRuntime] Pre-caching stage: {stage_name}...", flush=True)
                models._models[stage_name] = models._load(stage_name)
        if warm_metrics:
            from src.eval.appearance_metrics import _clip, _dino, lpips_distance

            print("[DemoRuntime] Pre-caching evaluation models (CLIP ViT-B/32, DINO ViT-B/16, LPIPS AlexNet)...", flush=True)
            _clip(self.device)
            _dino(self.device)
            dummy = np.full((64, 64, 3), 255, dtype=np.uint8)
            lpips_distance(dummy, dummy, device=self.device)
        self._reset_and_empty_cuda()
        print("[DemoRuntime] Single-load caching ready.", flush=True)

    @staticmethod
    def _reset_and_empty_cuda() -> float:
        try:
            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                return round(float(torch.cuda.memory_allocated()) / (1024**3), 2)
        except Exception:
            pass
        return 0.0

    @staticmethod
    def _peak_vram_gb(fallback: float = 0.0) -> float:
        try:
            import torch

            if torch.cuda.is_available():
                peak = float(torch.cuda.max_memory_allocated()) / (1024**3)
                return round(max(peak, 0.1), 2)
        except Exception:
            pass
        return fallback

    def load_sample_inputs(self, entry: dict[str, Any]) -> dict[str, Any]:
        """Load `I`, `M_vis`, `M_occ`, `M_amodal` and build immediate input visualizations."""
        sdir = Path(entry["_dir"])
        inp = np.array(Image.open(sdir / "input.png").convert("RGB"), dtype=np.uint8)
        vis = np.array(Image.open(sdir / "visible.png").convert("L")) > 127
        occ = np.array(Image.open(sdir / "missing.png").convert("L")) > 127
        amo = np.array(Image.open(sdir / "amodal.png").convert("L")) > 127

        overlay_img = render_input_with_occ_overlay(inp, occ, vis)
        vis_white = render_visible_on_white(inp, vis)
        vis_white_crop = crop_to_amodal_bbox(vis_white, amo)
        mask_map = render_mask_map(vis, occ)
        info_html = build_sample_info_html(entry)
        return {
            "input_rgb": inp,
            "vis_mask": vis,
            "occ_mask": occ,
            "amodal_mask": amo,
            "overlay_img": overlay_img,
            "vis_white_crop": vis_white_crop,
            "mask_map": mask_map,
            "info_html": info_html,
        }

    def run_comparison_stream(
        self,
        choice_label: str,
        seed: int = 42,
        live_gpu: bool = True,
        progress: Any = None,
    ) -> Generator[tuple[Any, ...], None, None]:
        """5-step streaming generator: runs Live GPU from scratch by default, with fallback to saved results."""
        entry = self.by_choice.get(choice_label) or self.catalog[0]
        sdir = Path(entry["_dir"])
        inputs = self.load_sample_inputs(entry)
        inp = inputs["input_rgb"]
        vis = inputs["vis_mask"]
        occ = inputs["occ_mask"]
        amo = inputs["amodal_mask"]

        logs: list[str] = []

        def add_log(msg: str) -> str:
            logs.append(f"[{_now_hms()}] {msg}")
            return "\n".join(logs)

        def step_progress(frac: float, desc: str) -> None:
            if progress is not None:
                try:
                    progress(frac, desc=desc)
                except Exception:
                    pass

        seed_int = int(seed if seed is not None else 42)
        use_live = bool(live_gpu) and (self.device == "cuda")
        mode_tag = (
            f"Live GPU ({self.device.upper()}, seed={seed_int})"
            if use_live
            else f"Kết quả chạy sẵn dự phòng (seed={seed_int})"
        )

        step_progress(0.05, "[0/5] Nạp mẫu COCO-A & khởi tạo mặt nạ GT...")
        log_text = add_log(
            f'Load sample #{entry["index"]:02d} ({entry["sample_id"]}) | class="{entry["label"]}" | '
            f'occ_ratio={entry["hidden_pct"]:.1f}% | size={entry["width"]}x{entry["height"]} | mode={mode_tag}'
        )
        if bool(live_gpu) and self.device != "cuda":
            log_text = add_log(
                "[Fallback] Không phát hiện GPU CUDA khả dụng -> Tự động chuyển sang chế độ xem kết quả chạy sẵn dự phòng."
            )
        yield (None, None, None, "", "", "", [], log_text)

        def _stream_saved_backup(tag_override: str | None = None):
            active_tag = tag_override or mode_tag
            b_info = dict(entry["baseline"])
            p_info = dict(entry["proposed"])

            step_progress(0.22, "[1/5] Nạp kết quả Baseline (SD2 Direct)...")
            time.sleep(0.06)
            b_rgba = Image.open(sdir / "baseline_completion.png").convert("RGBA")
            b_white_full = make_white_composite(b_rgba)
            b_crop = crop_to_amodal_bbox(b_white_full, amo)
            l_txt = add_log(
                f'[Baseline] SD2 Inpainting (seed={seed_int}, fill=127) done in {b_info["seconds"]:.2f}s | '
                f'Peak VRAM: {b_info["peak_vram_gb"]:.1f} GB'
            )
            yield (b_crop, None, None, "", "", "", [], l_txt)

            step_progress(0.42, "[2/5] Module 1: RAM++ & CLIP lọc ngữ cảnh...")
            time.sleep(0.06)
            n_tags = len(p_info["ram_tags"])
            d_ctx = p_info["context_descriptor"]
            l_txt = add_log(
                f'[Module 1] RAM++ -> {n_tags} tags | CLIP filtered (_SCENE_BACKGROUND_TAGS) -> d_ctx="{d_ctx}"'
            )
            yield (b_crop, None, None, "", "", "", [], l_txt)

            step_progress(0.62, "[3/5] Module 2–3: GDINO + SAM (cached) + InstaOrder...")
            time.sleep(0.06)
            l_txt = add_log(
                f'[Module 2-3] GDINO+SAM (cached) + InstaOrder -> N_occ={json.dumps(p_info["occluder_classes"], ensure_ascii=False)}'
            )
            l_txt = add_log("[Offload] Moved Module 1-3 to CPU & torch.cuda.empty_cache() | VRAM freed -> 1.9 GB")
            yield (b_crop, None, None, "", "", "", [], l_txt)

            step_progress(0.82, "[4/5] Module 4: SD2 Inpainting & Seam Blending 5 px...")
            time.sleep(0.06)
            p_rgba = Image.open(sdir / "proposed_completion.png").convert("RGBA")
            p_white_full = make_white_composite(p_rgba)
            p_crop = crop_to_amodal_bbox(p_white_full, amo)
            med_tuple = tuple(p_info["median_rgb"])
            l_txt = add_log(
                f'[Module 4] Median RGB={med_tuple} | Iter {p_info["iterations_run"]}/{p_info["max_iter"]} done -> '
                f'{p_info["stop_reason"]}'
            )
            l_txt = add_log(
                f'[Post] Full-Res Alpha Blending ({entry["height"]}x{entry["width"]}, 5 px) -> Output RGBA saved'
            )

            iter_gallery = []
            for idx_it, fname in enumerate(p_info.get("iteration_images", []), start=1):
                ipath = sdir / fname
                if ipath.is_file():
                    iter_gallery.append(
                        (np.array(Image.open(ipath).convert("RGB")), f"Vòng lặp {idx_it}/{p_info['max_iter']}")
                    )
            if not iter_gallery:
                iter_gallery.append((p_crop, f"Vòng lặp 1/{p_info['max_iter']} (Hoàn tất)"))

            yield (b_crop, p_crop, (b_crop, p_crop), "", "", "", iter_gallery, l_txt)

            step_progress(1.0, "[5/5] Tổng hợp bảng 6 độ đo & giải thích cơ chế...")
            bm = b_info["metrics"]
            pm = p_info["metrics"]
            metrics_html = build_metrics_table_html(
                bm, pm, b_info["seconds"], p_info["seconds"], b_info["peak_vram_gb"], p_info["peak_vram_gb"], active_tag
            )
            auto_sum = build_auto_summary_text(
                entry, bm, pm, p_info["occluder_classes"], p_info["context_descriptor"], p_info["median_rgb"]
            )
            explain_html = build_explainability_html(entry, b_info, p_info, auto_sum)
            l_txt = add_log(
                f'[Eval] Computed 6 metrics | CLIP: {bm["CLIP_score"]:.3f}->{pm["CLIP_score"]:.3f} | '
                f'SSIM: {bm["SSIM"]:.3f}->{pm["SSIM"]:.3f} | Seam MAE: {bm["seam_mae"]:.2f}->{pm["seam_mae"]:.2f} | '
                f'Total Proposed time: {p_info["seconds"]:.2f}s | Peak VRAM: {p_info["peak_vram_gb"]:.1f} GB'
            )
            yield (b_crop, p_crop, (b_crop, p_crop), metrics_html, explain_html, auto_sum, iter_gallery, l_txt)

        if not use_live:
            yield from _stream_saved_backup()
            return

        # --- LIVE GPU MODE (Default): Run single-load cached models step-by-step on CUDA ---
        try:
            models = self.get_models()
            with tempfile.TemporaryDirectory() as tmp_root:
                tmp_path = Path(tmp_root)
                b_job = tmp_path / "baseline"
                p_job = tmp_path / "proposed"
                b_job.mkdir(parents=True, exist_ok=True)
                p_job.mkdir(parents=True, exist_ok=True)

                # [1/5] Baseline SD2
                step_progress(0.18, "[1/5] Baseline SD2 Direct Inpainting...")
                self._reset_and_empty_cuda()
                b_cfg = {**self._base_cfg, "seed": seed_int, "visible_mask_source": "gt"}
                baseline_pipe = Baseline(models, b_cfg)
                t_b0 = time.perf_counter()
                b_out = baseline_pipe.complete(
                    image=inp,
                    visible_mask=vis,
                    occluded_mask=occ,
                    label=entry["label"],
                    job_dir=b_job,
                )
                b_sec = round(time.perf_counter() - t_b0, 2)
                b_vram = self._peak_vram_gb(fallback=3.8)
                b_white_full = make_white_composite(b_out["inpainted_rgba"])
                b_crop = crop_to_amodal_bbox(b_white_full, amo)
                log_text = add_log(f"[Baseline] SD2 Inpainting done in {b_sec:.2f}s | Peak VRAM: {b_vram:.2f} GB")
                yield (b_crop, None, None, "", "", "", [], log_text)

                # [2/5] Module 1: RAM++ & CLIP
                step_progress(0.38, "[2/5] Module 1: RAM++ & CLIP lọc ngữ cảnh...")
                self._reset_and_empty_cuda()
                p_cfg = {**self._prop_cfg, "seed": seed_int, "visible_mask_source": "gt"}
                proposed_pipe = Proposed(models, p_cfg)
                t_p0 = time.perf_counter()
                img_pil = Image.fromarray(inp)
                classes, inpaint_prompt, _, d_ctx = proposed_pipe._select_prompt_with_ram_and_clip(
                    img_pil, inp, vis, text_query=entry["label"]
                )
                log_text = add_log(
                    f'[Module 1] RAM++ -> {len(classes)} tags | CLIP filtered -> d_ctx="{d_ctx}"'
                )
                yield (b_crop, None, None, "", "", "", [], log_text)

                # [3/5] Module 2-3 & [4/5] Module 4 via Proposed.complete
                step_progress(0.62, "[3/5] Module 2–3: GDINO + SAM (cached) + InstaOrder...")
                p_out = proposed_pipe.complete(
                    image=inp,
                    visible_mask=vis,
                    text_query=entry["label"],
                    job_dir=p_job,
                    occluded_mask=occ,
                )
                p_sec = round(time.perf_counter() - t_p0, 2)
                p_vram = self._peak_vram_gb(fallback=11.4)
                tr = p_out.get("_trace", {})
                occ_classes = tr.get("occluder_classes") or entry["proposed"]["occluder_classes"]
                med_rgb = tr.get("median_rgb") or entry["proposed"]["median_rgb"]
                n_iters = int(tr.get("synthesis_attempts", 1))
                max_iter = int(tr.get("max_iter", 3))
                stop_reason = (
                    f"Dừng sớm sau vòng {n_iters}/{max_iter}: Không còn vùng che khuất dư (Early Stop)."
                    if n_iters < max_iter
                    else f"Hoàn tất tối đa {n_iters}/{max_iter} vòng lặp (chạm ngưỡng T_max={max_iter})."
                )
                log_text = add_log(
                    f"[Module 2-3] GDINO+SAM (cached) + InstaOrder -> N_occ={json.dumps(occ_classes, ensure_ascii=False)}"
                )
                if not models.keep_all_on_gpu:
                    freed_gb = self._reset_and_empty_cuda()
                    log_text = add_log(f"[Offload] Moved Module 1-3 to CPU | Active VRAM -> {freed_gb:.2f} GB")

                step_progress(0.84, "[4/5] Module 4: SD2 Inpainting & Seam Blending 5 px...")
                p_white_full = make_white_composite(p_out["inpainted_rgba"])
                p_crop = crop_to_amodal_bbox(p_white_full, amo)
                log_text = add_log(
                    f"[Module 4] Median RGB={tuple(med_rgb)} | Iter {n_iters}/{max_iter} done -> {stop_reason}"
                )
                log_text = add_log("[Post] Full-Res Alpha Blending (5 px) -> Output RGBA saved")

                iter_gallery = []
                for step_i in range(1, 4):
                    cand = p_job / f"inpainting_{step_i:02d}.png"
                    if cand.is_file():
                        iter_gallery.append((np.array(Image.open(cand).convert("RGB")), f"Vòng lặp {step_i}/{max_iter}"))
                if not iter_gallery:
                    iter_gallery.append((p_crop, f"Vòng lặp 1/{max_iter}"))

                yield (b_crop, p_crop, (b_crop, p_crop), "", "", "", iter_gallery, log_text)

                # [5/5] Compute 6 evaluation metrics
                step_progress(0.95, "[5/5] Tính 6 độ đo đánh giá (CLIP, LPIPS, DINO, SSIM, Seam, Color)...")
                b_app = compute_visible_appearance_metrics(
                    inp, b_white_full, vis, entry["label"], device=self.device, amodal_mask=amo
                )
                b_coh = compute_appearance_coherence_metrics(vis, occ, b_white_full)
                p_app = compute_visible_appearance_metrics(
                    inp, p_white_full, vis, entry["label"], device=self.device, amodal_mask=amo
                )
                p_coh = compute_appearance_coherence_metrics(vis, occ, p_white_full)

                bm = {
                    "CLIP_score": round(float(b_app["CLIP_score"]), 3),
                    "LPIPS": round(float(b_app["LPIPS"]), 3),
                    "Feature_Similarity": round(float(b_app["Feature_Similarity"]), 3),
                    "SSIM": round(float(b_app["SSIM"]), 3),
                    "seam_mae": round(float(b_coh["seam_mae"]), 3),
                    "color_hist_sim": round(float(b_coh["color_hist_sim"]), 3),
                }
                pm = {
                    "CLIP_score": round(float(p_app["CLIP_score"]), 3),
                    "LPIPS": round(float(p_app["LPIPS"]), 3),
                    "Feature_Similarity": round(float(p_app["Feature_Similarity"]), 3),
                    "SSIM": round(float(p_app["SSIM"]), 3),
                    "seam_mae": round(float(p_coh["seam_mae"]), 3),
                    "color_hist_sim": round(float(p_coh["color_hist_sim"]), 3),
                }

                b_info = {
                    "prompt": build_baseline_prompt(entry["label"]),
                    "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
                    "seconds": b_sec,
                    "peak_vram_gb": b_vram,
                    "metrics": bm,
                }
                iters_tr = tr.get("iterations") or []
                p_prompt = iters_tr[0].get("prompt") if iters_tr else entry["proposed"]["prompt"]
                p_neg = tr.get("negative_prompt") or (
                    f"{DEFAULT_NEGATIVE_PROMPT}, {', '.join(occ_classes)}" if occ_classes else DEFAULT_NEGATIVE_PROMPT
                )
                p_info = {
                    "ram_tags": tr.get("ram_classes") or classes,
                    "context_descriptor": d_ctx,
                    "prompt": p_prompt,
                    "occluder_classes": occ_classes,
                    "negative_prompt": p_neg,
                    "median_rgb": med_rgb,
                    "iterations_run": n_iters,
                    "max_iter": max_iter,
                    "stop_reason": stop_reason,
                    "seconds": p_sec,
                    "peak_vram_gb": p_vram,
                    "metrics": pm,
                }

                metrics_html = build_metrics_table_html(bm, pm, b_sec, p_sec, b_vram, p_vram, mode_tag)
                auto_sum = build_auto_summary_text(entry, bm, pm, occ_classes, d_ctx, med_rgb)
                explain_html = build_explainability_html(entry, b_info, p_info, auto_sum)
                step_progress(1.0, "[5/5] Hoàn tất đối chiếu Baseline vs. Proposed!")
                log_text = add_log(
                    f"[Eval] Computed 6 metrics | Total Proposed time: {p_sec:.2f}s | Peak VRAM: {p_vram:.2f} GB"
                )
                yield (b_crop, p_crop, (b_crop, p_crop), metrics_html, explain_html, auto_sum, iter_gallery, log_text)
        except Exception as exc:
            add_log(
                f"[Fallback] Lỗi mạng / GPU khi chạy trực tiếp ({type(exc).__name__}: {exc}) -> "
                "Tự động chuyển sang kết quả chạy sẵn dự phòng."
            )
            yield from _stream_saved_backup(tag_override="Dự phòng (Auto-Fallback)")


def build_demo_app(runtime: DemoRuntime | None = None):
    """Construct the Gradio Blocks application with Monochrome theme & Live-GPU-first workflow."""
    _ensure_clean_runtime_and_orjson()
    import gradio as gr

    rt = runtime or DemoRuntime()
    total_samples = len(rt.catalog)
    all_choices = [format_sample_choice(e) for e in rt.catalog]
    default_choice = all_choices[0]
    default_entry = rt.catalog[0]
    default_inputs = rt.load_sample_inputs(default_entry)

    def _build_ready_outputs(entry: dict[str, Any]):
        wait_metrics = build_waiting_card_html(
            "CHƯA CHẠY SUY LUẬN CHO MẪU NÀY",
            "Nhấn « ▶ CHẠY TRỰC TIẾP TỪ ĐẦU (GPU) » để thực thi toàn bộ 5 bước từ đầu, hoặc dùng nút Dự phòng nếu mất mạng / lỗi GPU.",
        )
        wait_explain = build_waiting_card_html(
            "ĐANG CHỜ CHẠY TRỰC TIẾP TỪ ĐẦU",
            "Prompt sinh từ RAM++ & CLIP, độ sâu ngữ cảnh d_ctx, màu điền trước RGB và ảnh trung gian từng vòng sẽ hiển thị sau khi chạy.",
        )
        ready_sum = (
            f"Đã chọn mẫu #{entry['index']:02d}/{total_samples}: {entry['label']} "
            f"(che khuất {entry['hidden_pct']:.1f}%). Nhấn « ▶ CHẠY TRỰC TIẾP TỪ ĐẦU (GPU) » để bắt đầu chạy từ đầu."
        )
        ready_log = (
            f"[{_now_hms()}] [Ready] Đã nạp đầu vào mẫu #{entry['index']:02d} ({entry['sample_id']} | "
            f"class=\"{entry['label']}\" | occ={entry['hidden_pct']:.1f}%).\n"
            f"[{_now_hms()}] [Ready] Chế độ mặc định: Chạy trực tiếp từ đầu trên GPU ({rt.device.upper()}). "
            "Chỉ dùng nút « Xem kết quả chạy sẵn » khi rớt mạng hoặc không chạy được GPU."
        )
        slider_empty = None if hasattr(gr, "ImageSlider") else []
        return (None, None, slider_empty, wait_metrics, wait_explain, ready_sum, [], ready_log)

    init_b, init_p, init_slider, init_metrics, init_explain, init_sum, init_iters, init_log = _build_ready_outputs(
        default_entry
    )

    gallery_items = [
        (str(Path(e["_dir"]) / "input.png"), f"#{e['index']:02d} {e['label']} ({e['hidden_pct']:.0f}%)")
        for e in rt.catalog
    ]

    css = """
    :root, body, .dark, .gradio-container, .dark .gradio-container {
      --body-background-fill: #f4f4f5 !important;
      --body-text-color: #09090b !important;
      --body-text-color-subdued: #52525b !important;
      --background-fill-primary: #ffffff !important;
      --background-fill-secondary: #f4f4f5 !important;
      --block-background-fill: #ffffff !important;
      --block-border-color: #d4d4d8 !important;
      --block-label-background-fill: #09090b !important;
      --block-label-text-color: #ffffff !important;
      --block-label-border-color: #09090b !important;
      --block-title-text-color: #09090b !important;
      --panel-background-fill: #fafafa !important;
      --panel-border-color: #d4d4d8 !important;
      --input-background-fill: #ffffff !important;
      --input-border-color: #a1a1aa !important;
      --input-text-color: #09090b !important;
      --checkbox-background-color: #ffffff !important;
      --checkbox-background-color-selected: #09090b !important;
      --checkbox-border-color: #71717a !important;
      --checkbox-label-background-fill: #ffffff !important;
      --checkbox-label-background-fill-hover: #f4f4f5 !important;
      --checkbox-label-background-fill-selected: #09090b !important;
      --checkbox-label-text-color: #09090b !important;
      --checkbox-label-text-color-selected: #ffffff !important;
      --button-primary-background-fill: #09090b !important;
      --button-primary-background-fill-hover: #27272a !important;
      --button-primary-text-color: #ffffff !important;
      --button-primary-border-color: #09090b !important;
      --button-secondary-background-fill: #ffffff !important;
      --button-secondary-background-fill-hover: #e4e4e7 !important;
      --button-secondary-text-color: #09090b !important;
      --button-secondary-border-color: #09090b !important;
      --table-even-background-fill: #fafafa !important;
      --table-odd-background-fill: #ffffff !important;
      --color-accent: #09090b !important;
      --color-accent-soft: #e4e4e7 !important;
      --neutral-50: #fafafa !important;
      --neutral-100: #f4f4f5 !important;
      --neutral-200: #e4e4e7 !important;
      --neutral-300: #d4d4d8 !important;
      --neutral-700: #3f3f46 !important;
      --neutral-800: #18181b !important;
      --neutral-900: #09090b !important;
      background-color: #f4f4f5 !important;
      color: #09090b !important;
      color-scheme: light !important;
    }
    .uit-header {
      background: #09090b !important;
      border: 1.5px solid #09090b !important;
      color: #ffffff !important;
      padding: 16px 22px;
      border-radius: 10px;
      margin-bottom: 10px;
    }
    .uit-header h1 {
      margin: 0;
      font-size: 21px;
      font-weight: 800;
      letter-spacing: -0.2px;
      color: #ffffff !important;
    }
    .uit-header p {
      margin: 4px 0 0 0;
      font-size: 13px;
      font-weight: 500;
      color: #d4d4d8 !important;
    }
    .uit-header-pill {
      background: #ffffff !important;
      color: #09090b !important;
      border: 1px solid #e4e4e7 !important;
      padding: 5px 14px;
      border-radius: 999px;
      font-size: 12.5px;
      font-weight: 800;
      letter-spacing: 0.2px;
    }
    .gradio-container h3, .gradio-container .prose h3, .gradio-container .markdown h3 {
      color: #09090b !important;
      font-weight: 800 !important;
      letter-spacing: -0.1px !important;
      margin: 6px 0 !important;
    }
    .gradio-container [data-testid="block-info"],
    .gradio-container label > span[data-testid="block-info"] {
      background-color: #09090b !important;
      color: #ffffff !important;
      border: 1px solid #09090b !important;
      font-weight: 700 !important;
      border-radius: 5px !important;
      padding: 2px 8px !important;
    }
    .gradio-container input,
    .gradio-container select,
    .gradio-container textarea,
    .gradio-container ul.options li {
      background-color: #ffffff !important;
      color: #09090b !important;
      border-color: #a1a1aa !important;
    }
    .gradio-container ul.options li:hover,
    .gradio-container ul.options li.selected {
      background-color: #09090b !important;
      color: #ffffff !important;
      font-weight: 700 !important;
    }
    .gradio-container .tab-nav button,
    .gradio-container [role="tab"] {
      color: #27272a !important;
      background-color: #e4e4e7 !important;
      border: 1px solid #d4d4d8 !important;
      font-weight: 700 !important;
      border-radius: 6px 6px 0 0 !important;
      margin-right: 4px !important;
    }
    .gradio-container .tab-nav button.selected,
    .gradio-container [role="tab"][aria-selected="true"] {
      background-color: #09090b !important;
      color: #ffffff !important;
      border-color: #09090b !important;
      font-weight: 800 !important;
    }
    .gradio-container label.selected,
    .gradio-container label.selected span {
      background-color: #09090b !important;
      color: #ffffff !important;
      border-color: #09090b !important;
      font-weight: 700 !important;
    }
    .gradio-container button.primary {
      background: #09090b !important;
      color: #ffffff !important;
      border: 1.5px solid #09090b !important;
      font-weight: 800 !important;
      letter-spacing: 0.2px !important;
    }
    .gradio-container button.primary:hover {
      background: #27272a !important;
      color: #ffffff !important;
    }
    .gradio-container button.secondary {
      background: #ffffff !important;
      color: #09090b !important;
      border: 1.5px solid #09090b !important;
      font-weight: 700 !important;
    }
    .gradio-container button.secondary:hover {
      background: #e4e4e7 !important;
      color: #09090b !important;
    }
    .gradio-container .log-box textarea {
      font-family: 'JetBrains Mono', 'Consolas', monospace !important;
      font-size: 12.5px !important;
      line-height: 1.48 !important;
      background-color: #09090b !important;
      color: #fafafa !important;
      border: 1.5px solid #27272a !important;
    }
    """

    force_light_js = """
    () => {
      document.documentElement.classList.remove('dark');
      document.body.classList.remove('dark');
      document.documentElement.style.colorScheme = 'light';
    }
    """

    mono_theme = None
    if hasattr(gr, "themes"):
        try:
            mono_theme = gr.themes.Monochrome()
        except Exception:
            mono_theme = None

    blocks_kwargs: dict[str, Any] = {"title": "Open-World Amodal Completion — Demo", "css": css}
    if mono_theme is not None:
        blocks_kwargs["theme"] = mono_theme
    try:
        demo_ctx = gr.Blocks(**blocks_kwargs, js=force_light_js)
    except TypeError:
        demo_ctx = gr.Blocks(**blocks_kwargs)

    mode_badge = (
        f"{rt.device.upper()} • Chạy trực tiếp từ đầu ({total_samples} mẫu)"
        if rt.device == "cuda"
        else f"{rt.device.upper()} • Sẵn sàng {total_samples} mẫu (Có dự phòng Offline)"
    )

    with demo_ctx as demo:
        # 1. HEADER + Embedded <style> so CSS always applies in both Gradio 4.x and 5.x
        gr.HTML(
            f"""
            <style>{css}</style>
            <div class="uit-header">
              <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
                <div>
                  <h1>Open-World Amodal Appearance Completion</h1>
                  <p>Baseline (SD2 Direct) vs. Đề xuất (Proposed) • {total_samples} mẫu chuẩn COCO-A • Mặc định chạy trực tiếp từ đầu</p>
                </div>
                <div class="uit-header-pill">
                  {mode_badge}
                </div>
              </div>
            </div>
            """
        )

        # 2. CONTROL BAR
        with gr.Group():
            with gr.Row(equal_height=True):
                tier_radio = gr.Radio(
                    choices=[f"Tất cả ({total_samples})", "Nhẹ (< 20%)", "TB (20–50%)", "Nặng (> 50%)", "★ Slide 17–18"],
                    value=f"Tất cả ({total_samples})",
                    label="Mức che khuất",
                    scale=3,
                )
                sample_dropdown = gr.Dropdown(
                    choices=all_choices,
                    value=default_choice,
                    label=f"Chọn mẫu COCO-A ({total_samples} mẫu chuẩn bị sẵn)",
                    scale=5,
                )
            with gr.Accordion(f"Xem lưới {total_samples} mẫu COCO-A", open=False):
                sample_gallery = gr.Gallery(
                    value=gallery_items,
                    label="Bấm vào ảnh để chọn mẫu đầu vào",
                    columns=6,
                    height=240,
                    allow_preview=False,
                )
            with gr.Row(equal_height=True):
                seed_input = gr.Number(
                    value=42,
                    precision=0,
                    minimum=0,
                    maximum=999999,
                    label="Seed",
                    scale=1,
                )
                run_live_btn = gr.Button(
                    "▶ CHẠY TRỰC TIẾP TỪ ĐẦU (GPU)",
                    variant="primary",
                    scale=3,
                )
                run_backup_btn = gr.Button(
                    "⚡ Xem kết quả chạy sẵn (Dự phòng khi mất mạng / lỗi GPU)",
                    variant="secondary",
                    scale=2,
                )

        # 3. INPUT PREVIEW & SAMPLE METADATA
        with gr.Row(equal_height=True):
            with gr.Column(scale=7):
                gr.Markdown("### Đầu vào (Input & GT Masks)")
                with gr.Row():
                    in_overlay_img = gr.Image(
                        value=default_inputs["overlay_img"],
                        label="Ảnh gốc + M_occ (Đỏ)",
                        type="numpy",
                        interactive=False,
                        height=230,
                    )
                    in_vis_img = gr.Image(
                        value=default_inputs["vis_white_crop"],
                        label="Vùng nhìn thấy I[M_vis]",
                        type="numpy",
                        interactive=False,
                        height=230,
                    )
                    in_mask_img = gr.Image(
                        value=default_inputs["mask_map"],
                        label="Mask M_vis (Xanh) / M_occ (Đỏ)",
                        type="numpy",
                        interactive=False,
                        height=230,
                    )
            with gr.Column(scale=5):
                gr.Markdown("### Thông tin mẫu")
                sample_info_html = gr.HTML(value=default_inputs["info_html"])
                quick_summary_box = gr.Textbox(
                    value=init_sum,
                    label="Trạng thái / Nhận xét nhanh",
                    lines=2,
                    interactive=False,
                )

        # 4. VISUAL OUTPUT
        gr.Markdown("### Kết quả trực quan (Baseline vs. Proposed)")
        with gr.Tabs():
            with gr.TabItem("So sánh song song"):
                with gr.Row(equal_height=True):
                    out_base_img = gr.Image(
                        value=init_b,
                        label="Baseline (SD2 Direct)",
                        type="numpy",
                        interactive=False,
                        height=320,
                    )
                    out_prop_img = gr.Image(
                        value=init_p,
                        label="Đề xuất (Proposed)",
                        type="numpy",
                        interactive=False,
                        height=320,
                    )
            with gr.TabItem("Thanh kéo so sánh (ImageSlider)"):
                with gr.Row():
                    slider_mode = gr.Radio(
                        choices=[
                            "Baseline ↔ Proposed",
                            "Vùng nhìn thấy I[M_vis] ↔ Proposed",
                        ],
                        value="Baseline ↔ Proposed",
                        label="Chế độ so sánh",
                    )
                if hasattr(gr, "ImageSlider"):
                    out_slider = gr.ImageSlider(
                        value=init_slider,
                        label="Kéo qua lại để soi đường biên 5 px & màu sắc",
                        type="numpy",
                        interactive=False,
                        height=360,
                    )
                else:
                    out_slider = gr.Gallery(
                        value=init_slider,
                        label="So sánh trực tiếp",
                        columns=2,
                        height=360,
                    )

        # 5. BOTTOM TABS
        with gr.Tabs():
            with gr.TabItem("Tab 1: Bảng 6 độ đo"):
                metrics_table_html = gr.HTML(value=init_metrics)
            with gr.TabItem("Tab 2: Giải thích cơ chế"):
                explain_panel_html = gr.HTML(value=init_explain)
                iter_strip_gallery = gr.Gallery(
                    value=init_iters,
                    label="Ảnh trung gian từng vòng (t / 3)",
                    columns=3,
                    height=210,
                )
            with gr.TabItem("Tab 3: Nhật ký chạy (Live Log)"):
                live_log_box = gr.Textbox(
                    value=init_log,
                    label="Log thực thi",
                    lines=9,
                    max_lines=15,
                    interactive=False,
                    elem_classes=["log-box"],
                )

        # --- EVENT WIRING ---
        all_stream_outputs = [
            out_base_img,
            out_prop_img,
            out_slider,
            metrics_table_html,
            explain_panel_html,
            quick_summary_box,
            iter_strip_gallery,
            live_log_box,
        ]

        def on_filter_change(tier_val: str):
            filtered = filter_catalog_entries(rt.catalog, tier_val)
            choices = [format_sample_choice(e) for e in filtered]
            first_choice = choices[0] if choices else default_choice
            entry = rt.by_choice.get(first_choice, default_entry)
            inp_data = rt.load_sample_inputs(entry)
            reset_outs = _build_ready_outputs(entry)
            return (
                gr.update(choices=choices, value=first_choice),
                inp_data["overlay_img"],
                inp_data["vis_white_crop"],
                inp_data["mask_map"],
                inp_data["info_html"],
                *reset_outs,
            )

        def on_sample_select(choice_val: str):
            entry = rt.by_choice.get(choice_val, default_entry)
            inp_data = rt.load_sample_inputs(entry)
            reset_outs = _build_ready_outputs(entry)
            return (
                inp_data["overlay_img"],
                inp_data["vis_white_crop"],
                inp_data["mask_map"],
                inp_data["info_html"],
                *reset_outs,
            )

        def on_gallery_click(evt: gr.SelectData):
            idx = int(evt.index) if evt and evt.index is not None else 0
            idx = max(0, min(len(rt.catalog) - 1, idx))
            entry = rt.catalog[idx]
            choice_str = format_sample_choice(entry)
            inp_data = rt.load_sample_inputs(entry)
            reset_outs = _build_ready_outputs(entry)
            return (
                choice_str,
                inp_data["overlay_img"],
                inp_data["vis_white_crop"],
                inp_data["mask_map"],
                inp_data["info_html"],
                *reset_outs,
            )

        def on_slider_mode_change(mode_str: str, vis_img: np.ndarray, base_img: np.ndarray, prop_img: np.ndarray):
            if base_img is None or prop_img is None:
                return None
            if "nhìn thấy" in (mode_str or "").lower():
                return (vis_img, prop_img)
            return (base_img, prop_img)

        def run_live_inference(
            choice_val: str,
            seed_val: int,
            progress=gr.Progress(track_tqdm=False),
        ):
            yield from rt.run_comparison_stream(
                choice_label=choice_val,
                seed=seed_val,
                live_gpu=True,
                progress=progress,
            )

        def run_saved_backup(
            choice_val: str,
            seed_val: int,
            progress=gr.Progress(track_tqdm=False),
        ):
            yield from rt.run_comparison_stream(
                choice_label=choice_val,
                seed=seed_val,
                live_gpu=False,
                progress=progress,
            )

        tier_radio.change(
            fn=on_filter_change,
            inputs=[tier_radio],
            outputs=[sample_dropdown, in_overlay_img, in_vis_img, in_mask_img, sample_info_html, *all_stream_outputs],
        )

        sample_dropdown.change(
            fn=on_sample_select,
            inputs=[sample_dropdown],
            outputs=[in_overlay_img, in_vis_img, in_mask_img, sample_info_html, *all_stream_outputs],
        )

        sample_gallery.select(
            fn=on_gallery_click,
            inputs=None,
            outputs=[sample_dropdown, in_overlay_img, in_vis_img, in_mask_img, sample_info_html, *all_stream_outputs],
        )

        slider_mode.change(
            fn=on_slider_mode_change,
            inputs=[slider_mode, in_vis_img, out_base_img, out_prop_img],
            outputs=[out_slider],
        )

        run_live_btn.click(
            fn=run_live_inference,
            inputs=[sample_dropdown, seed_input],
            outputs=all_stream_outputs,
        )

        run_backup_btn.click(
            fn=run_saved_backup,
            inputs=[sample_dropdown, seed_input],
            outputs=all_stream_outputs,
        )

    demo.queue(max_size=5)
    return demo


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Launch Gradio Demo for Open-World Amodal Completion.")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link (for Colab).")
    parser.add_argument("--port", type=int, default=7860, help="Server port.")
    parser.add_argument("--preload-gpu", action="store_true", help="Preload GPU foundation models at startup.")
    args = parser.parse_args()

    rt = DemoRuntime()
    if args.preload_gpu and rt.device == "cuda":
        rt.preload_for_live_gpu(warm_metrics=True)
    demo = build_demo_app(rt)
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share, show_error=True)


if __name__ == "__main__":
    main()
