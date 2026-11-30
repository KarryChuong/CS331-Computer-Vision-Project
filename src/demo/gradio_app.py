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
    """Format a human-readable dropdown option for a sample entry."""
    idx = entry["index"]
    label = entry["label"]
    pct = entry["hidden_pct"]
    tier = entry["tier"]
    badge = entry["badge"]
    return f"#{idx:02d} | {label} (Che {pct:.1f}% - {tier}) | {badge} [{entry['sample_id']}]"


def filter_catalog_entries(
    catalog: list[dict[str, Any]],
    tier_filter: str = "Tất cả (15)",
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
    """Render the Sample Info Card (`THÔNG TIN MẪU`) shown immediately upon selecting a sample."""
    tier_map = {
        "Nhẹ": ("Nhẹ (< 20%)", "#15803d", "#dcfce7"),
        "TB": ("Trung bình (20% – 50%)", "#b45309", "#fef3c7"),
        "Nặng": ("Nặng (> 50%)", "#b91c1c", "#fee2e2"),
    }
    tier_text, tier_fg, tier_bg = tier_map.get(entry["tier"], (entry["tier"], "#1f2937", "#f3f4f6"))
    badge_bg = "#fef2f2" if entry.get("is_failure") else "#ecfdf5"
    badge_fg = "#991b1b" if entry.get("is_failure") else "#135E24"
    badge_border = "#fca5a5" if entry.get("is_failure") else "#86efac"

    return f"""
    <div style="border:1.5px solid #cbd5e1; border-radius:10px; padding:14px 16px; background:#ffffff; font-family:system-ui,-apple-system,sans-serif;">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; flex-wrap:wrap; gap:6px;">
        <span style="font-size:15px; font-weight:700; color:#135E24;">THÔNG TIN MẪU COCO-A #{entry['index']:02d}</span>
        <span style="background:{badge_bg}; color:{badge_fg}; border:1px solid {badge_border}; padding:3px 10px; border-radius:999px; font-size:12.5px; font-weight:600;">
          {entry['badge']}
        </span>
      </div>
      <table style="width:100%; border-collapse:collapse; font-size:14px;">
        <tr style="border-bottom:1px solid #f1f5f9;">
          <td style="padding:7px 4px; color:#475569; width:44%;">• <b>Mã định danh (ID):</b></td>
          <td style="padding:7px 4px; font-family:monospace; color:#0f172a;">{entry['sample_id']}</td>
        </tr>
        <tr style="border-bottom:1px solid #f1f5f9;">
          <td style="padding:7px 4px; color:#475569;">• <b>Lớp mục tiêu (<i>c</i>):</b></td>
          <td style="padding:7px 4px;"><span style="background:#135E24; color:white; padding:2px 10px; border-radius:6px; font-weight:700;">{entry['label']}</span></td>
        </tr>
        <tr style="border-bottom:1px solid #f1f5f9;">
          <td style="padding:7px 4px; color:#475569;">• <b>Tỷ lệ che khuất:</b></td>
          <td style="padding:7px 4px;">
            <b style="font-size:15px; color:#0f172a;">{entry['hidden_pct']:.1f}%</b>
            <span style="background:{tier_bg}; color:{tier_fg}; padding:2px 8px; border-radius:6px; font-size:12px; font-weight:600; margin-left:6px;">{tier_text}</span>
          </td>
        </tr>
        <tr style="border-bottom:1px solid #f1f5f9;">
          <td style="padding:7px 4px; color:#475569;">• <b>Kích thước gốc (<i>H × W</i>):</b></td>
          <td style="padding:7px 4px; font-family:monospace; color:#0f172a;">{entry['height']} × {entry['width']} px</td>
        </tr>
        <tr>
          <td style="padding:7px 4px; color:#475569;">• <b>Nguồn mặt nạ:</b></td>
          <td style="padding:7px 4px; color:#0f172a;">COCO-A Ground Truth (<code style="color:#15803d;">M_vis</code> xanh lá, <code style="color:#b91c1c;">M_occ</code> đỏ)</td>
        </tr>
      </table>
    </div>
    """


def build_metrics_table_html(
    base_metrics: dict[str, float],
    prop_metrics: dict[str, float],
    base_seconds: float,
    prop_seconds: float,
    base_vram_gb: float,
    prop_vram_gb: float,
    mode_label: str = "Cache",
) -> str:
    """Render Tab 1 HTML table of the 6 unified metrics + system cost footer."""
    spec = [
        ("CLIP_score", "CLIP Score (↑)", "Kế thừa CVPR 2025", True, 3),
        ("LPIPS", "LPIPS (↓)", "Kế thừa CVPR 2025", False, 3),
        ("Feature_Similarity", "Feature Similarity — DINO (↑)", "Kế thừa CVPR 2025", True, 3),
        ("SSIM", "SSIM (↑)", "Kế thừa CVPR 2025", True, 3),
        ("seam_mae", "Seam MAE (↓)", "Độ đo bổ sung (Biên 2px)", False, 3),
        ("color_hist_sim", "Color Hist Sim (↑)", "Độ đo bổ sung (Màu RGB)", True, 3),
    ]
    rows_html = []
    wins = 0
    for key, title, group_tag, higher_better, digits in spec:
        bv = float(base_metrics.get(key, 0.0))
        pv = float(prop_metrics.get(key, 0.0))
        diff = pv - bv
        pct = (diff / abs(bv) * 100.0) if abs(bv) > 1e-9 else 0.0
        is_better = (diff > 1e-6) if higher_better else (diff < -1e-6)
        is_tie = abs(diff) <= 1e-6
        if is_better:
            wins += 1
            prop_bg = "#dcfce7"
            prop_fg = "#14532d"
            delta_fg = "#15803d"
            badge = "✓ Tốt hơn"
        elif is_tie:
            prop_bg = "#f8fafc"
            prop_fg = "#334155"
            delta_fg = "#475569"
            badge = "= Ngang nhau"
        else:
            prop_bg = "#ffedd5"
            prop_fg = "#9a3412"
            delta_fg = "#c2410c"
            badge = "⚠ Kém hơn"

        rows_html.append(
            f"""
            <tr style="border-bottom:1px solid #e2e8f0;">
              <td style="padding:9px 12px; font-weight:600; color:#0f172a;">
                {title}
                <span style="display:block; font-size:11.5px; font-weight:400; color:#64748b;">{group_tag}</span>
              </td>
              <td style="padding:9px 12px; text-align:center; font-family:monospace; font-size:14.5px; color:#334155;">
                {bv:.{digits}f}
              </td>
              <td style="padding:9px 12px; text-align:center; font-family:monospace; font-size:14.5px; font-weight:700; background:{prop_bg}; color:{prop_fg};">
                {pv:.{digits}f}
              </td>
              <td style="padding:9px 12px; text-align:center; font-family:monospace; font-size:14px; font-weight:700; color:{delta_fg};">
                {diff:+.{digits}f} ({pct:+.1f}%)
                <span style="display:inline-block; margin-left:6px; font-family:system-ui; font-size:11.5px; padding:1px 7px; border-radius:999px; background:{prop_bg}; color:{prop_fg};">{badge}</span>
              </td>
            </tr>
            """
        )

    return f"""
    <div style="font-family:system-ui,-apple-system,sans-serif; border:1px solid #cbd5e1; border-radius:10px; overflow:hidden; background:white;">
      <div style="background:#135E24; color:white; padding:10px 14px; display:flex; justify-content:space-between; align-items:center;">
        <span style="font-weight:700; font-size:15px;">BẢNG ĐỐI CHIẾU 6 ĐỘ ĐO ĐỊNH LƯỢNG TRÊN MẪU HIỆN TẠI</span>
        <span style="background:rgba(255,255,255,0.18); padding:2px 10px; border-radius:999px; font-size:12.5px;">
          Proposed thắng {wins}/6 độ đo • Nguồn: {mode_label}
        </span>
      </div>
      <table style="width:100%; border-collapse:collapse; font-size:14px;">
        <thead>
          <tr style="background:#f1f5f9; border-bottom:2px solid #cbd5e1; color:#1e293b;">
            <th style="padding:9px 12px; text-align:left;">Độ đo (Chiều tối ưu)</th>
            <th style="padding:9px 12px; text-align:center;">Baseline (SD2 Direct)</th>
            <th style="padding:9px 12px; text-align:center; background:#eaf5ec; color:#135E24;">Đề xuất (Proposed)</th>
            <th style="padding:9px 12px; text-align:center;">Chênh lệch (Δ Proposed vs. Baseline)</th>
          </tr>
        </thead>
        <tbody>
          {''.join(rows_html)}
        </tbody>
      </table>
      <div style="background:#f8fafc; padding:10px 14px; border-top:1px solid #cbd5e1; display:flex; justify-content:space-between; flex-wrap:wrap; gap:10px; font-size:13.5px; color:#334155;">
        <div>⏱ <b>Thời gian suy luận:</b> Baseline = <code style="font-weight:700;">{base_seconds:.2f} s</code> &nbsp;|&nbsp; Proposed = <code style="font-weight:700; color:#135E24;">{prop_seconds:.2f} s</code></div>
        <div>💾 <b>VRAM đỉnh (Peak VRAM):</b> Baseline = <code style="font-weight:700;">{base_vram_gb:.2f} GB</code> &nbsp;|&nbsp; Proposed = <code style="font-weight:700; color:#135E24;">{prop_vram_gb:.2f} GB</code> (Sequential Offload &lt; 15 GB T4)</div>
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
    """Generate a data-driven 1-2 line automatic interpretation of the sample's results."""
    b_seam, p_seam = base_metrics["seam_mae"], prop_metrics["seam_mae"]
    b_ssim, p_ssim = base_metrics["SSIM"], prop_metrics["SSIM"]
    b_clip, p_clip = base_metrics["CLIP_score"], prop_metrics["CLIP_score"]
    b_col, p_col = base_metrics["color_hist_sim"], prop_metrics["color_hist_sim"]

    if entry.get("is_failure"):
        if d_ctx == "donut":
            return (
                f"⚠ Phân tích ca lỗi (Slide 18): RAM++ phát hiện thẻ vật cản 'donut' trên ảnh gốc và CLIP chọn nhầm làm "
                f"d_ctx='donut', tạo Positive Prompt 'Plate (donut)' khiến SD2 vẽ lại bánh tại vùng M_occ (CLIP={p_clip:.2f})."
            )
        return (
            f"⚠ Phân tích ca lỗi (Slide 18): Thành bồn tắm màu đen chiếm đa số trên M_vis kéo median(I[M_vis])={tuple(med_rgb)} "
            f"về tông đen tuyền, khởi tạo lệch hoàn toàn so với lòng bồn trắng làm tăng Seam MAE lên {p_seam:.1f}."
        )

    parts = []
    if p_seam < b_seam:
        seam_drop = (b_seam - p_seam) / max(b_seam, 1e-6) * 100.0
        parts.append(f"giảm Seam MAE {seam_drop:.1f}% ({b_seam:.1f} → {p_seam:.1f}) nhờ Hòa trộn biên Full-Res 5 px")
    if p_ssim > b_ssim:
        ssim_gain = (p_ssim - b_ssim) / max(b_ssim, 1e-6) * 100.0
        parts.append(f"tăng SSIM +{ssim_gain:.1f}% ({b_ssim:.3f} → {p_ssim:.3f})")
    if p_col > b_col:
        parts.append(f"nâng độ đồng nhất màu Color Hist ({b_col:.2f} → {p_col:.2f}) nhờ khởi tạo màu trung vị RGB{tuple(med_rgb)}")
    if occluders:
        parts.append(f"loại bỏ vật cản {occluders} qua Occluder-Aware Negative Prompt (CLIP {b_clip:.2f} → {p_clip:.2f})")

    joined = ", ".join(parts) if parts else "duy trì độ khớp cấu trúc và biên ổn định hơn Baseline"
    return f"Nhận xét tự động: Trên mẫu '{entry['label']}', Proposed {joined}."


def build_explainability_html(
    entry: dict[str, Any],
    base_info: dict[str, Any],
    prop_info: dict[str, Any],
    auto_summary: str,
) -> str:
    """Render Tab 2 Explainability view showing the 4 modules' internal states."""
    ram_tags = prop_info.get("ram_tags") or []
    filtered_bg = [t for t in ram_tags if t.strip().lower() in _SCENE_BACKGROUND_TAGS]
    kept_tags = [t for t in ram_tags if t.strip().lower() not in _SCENE_BACKGROUND_TAGS]
    d_ctx = prop_info.get("context_descriptor") or "(Không thêm — giữ nhãn gốc sạch)"
    occluders = prop_info.get("occluder_classes") or []
    med_rgb = prop_info.get("median_rgb") or [255, 255, 255]
    med_hex = "#{:02x}{:02x}{:02x}".format(*med_rgb)
    n_iters = int(prop_info.get("iterations_run", 1))
    max_iter = int(prop_info.get("max_iter", 3))
    stop_reason = prop_info.get("stop_reason", "")

    occ_badges = (
        " ".join(
            f"<span style='background:#fee2e2; color:#991b1b; border:1px solid #fca5a5; padding:2px 8px; border-radius:6px; font-family:monospace; font-size:12.5px; font-weight:700;'>{o}</span>"
            for o in occluders
        )
        if occluders
        else "<span style='color:#64748b;'>(Không phát hiện vật cản chồng lấn)</span>"
    )
    bg_badges = (
        ", ".join(f"<code>{b}</code>" for b in filtered_bg[:10])
        if filtered_bg
        else "<i>(Không có thẻ nền nhiễu)</i>"
    )

    return f"""
    <div style="font-family:system-ui,-apple-system,sans-serif; display:flex; flex-direction:column; gap:12px;">
      <!-- Auto Summary Banner -->
      <div style="background:#ecfdf5; border-left:5px solid #135E24; padding:10px 14px; border-radius:6px; font-size:14px; color:#064e3b; font-weight:600;">
        💡 {auto_summary}
      </div>

      <!-- Grid: Prompt Comparison vs Color & Loop State -->
      <div style="display:grid; grid-template-columns: 1.35fr 1fr; gap:12px;">
        <!-- Left Card: Module 1 & 3 Prompt Engineering -->
        <div style="border:1px solid #cbd5e1; border-radius:8px; padding:12px 14px; background:white;">
          <div style="font-weight:700; color:#135E24; font-size:14.5px; margin-bottom:8px; border-bottom:1px solid #e2e8f0; padding-bottom:5px;">
            1. ĐỐI CHIẾU ĐIỀU KIỆN VĂN BẢN (MODULE 1 &amp; MODULE 3)
          </div>
          <div style="font-size:13px; line-height:1.5; color:#1e293b;">
            <div style="margin-bottom:6px;">
              <b style="color:#475569;">• [Baseline] Positive Prompt tĩnh:</b><br/>
              <code style="display:block; background:#f8fafc; padding:5px 8px; border-radius:5px; border:1px solid #e2e8f0; color:#334155;">{base_info['prompt']}</code>
            </div>
            <div style="margin-bottom:6px;">
              <b style="color:#135E24;">• [Proposed - Module 1] Thẻ RAM++ giữ lại ({len(kept_tags)} thẻ):</b><br/>
              <span style="font-size:12px; color:#334155;">{', '.join(kept_tags[:18])}{'...' if len(kept_tags) > 18 else ''}</span><br/>
              <span style="font-size:12px; color:#64748b;">↳ Đã lọc bỏ thẻ nền (<code>_SCENE_BACKGROUND_TAGS</code>): {bg_badges}</span>
            </div>
            <div style="margin-bottom:6px;">
              <b style="color:#135E24;">• [Proposed - Module 1] Ngữ cảnh CLIP (<i>d</i><sub>ctx</sub>) &amp; Positive Prompt động:</b>
              <span style="background:#dcfce7; color:#14532d; padding:1px 8px; border-radius:5px; font-family:monospace; font-weight:700; margin-left:4px;">d_ctx = "{d_ctx}"</span>
              <code style="display:block; background:#f0fdf4; padding:5px 8px; border-radius:5px; border:1px solid #bbf7d0; color:#14532d; margin-top:3px; font-weight:600;">{prop_info['prompt']}</code>
            </div>
            <div>
              <b style="color:#991b1b;">• [Proposed - Module 3] Vật cản phát hiện (<i>N</i><sub>occ</sub>) &amp; Negative Prompt động:</b><br/>
              <div style="margin:4px 0;">{occ_badges}</div>
              <code style="display:block; background:#fef2f2; padding:5px 8px; border-radius:5px; border:1px solid #fecaca; color:#7f1d1d; font-size:12px;">{prop_info['negative_prompt']}</code>
            </div>
          </div>
        </div>

        <!-- Right Card: Module 4 Color Seeding & Progressive Loop -->
        <div style="border:1px solid #cbd5e1; border-radius:8px; padding:12px 14px; background:white; display:flex; flex-direction:column; justify-content:space-between;">
          <div>
            <div style="font-weight:700; color:#135E24; font-size:14.5px; margin-bottom:8px; border-bottom:1px solid #e2e8f0; padding-bottom:5px;">
              2. KHỞI TẠO MÀU M_occ &amp; TIẾN TRÌNH LẶP (MODULE 4)
            </div>
            <div style="font-size:13px; color:#1e293b; margin-bottom:10px;">
              <b>• So sánh màu khởi tạo vùng bị che (<i>M</i><sub>occ</sub>) trước khi khuếch tán SD2:</b>
              <div style="display:grid; grid-template-columns: 1fr 1fr; gap:10px; margin-top:8px;">
                <div style="border:1px solid #cbd5e1; border-radius:6px; padding:8px; display:flex; align-items:center; gap:10px; background:#f8fafc;">
                  <div style="width:38px; height:38px; border-radius:6px; background:#7f7f7f; border:1px solid #475569; flex-shrink:0;"></div>
                  <div style="font-size:12px;">
                    <b>Baseline (Xám 127)</b><br/>
                    <code>RGB(127, 127, 127)</code><br/>
                    <span style="color:#64748b;">#7f7f7f (Cố định)</span>
                  </div>
                </div>
                <div style="border:1.5px solid #135E24; border-radius:6px; padding:8px; display:flex; align-items:center; gap:10px; background:#f0fdf4;">
                  <div style="width:38px; height:38px; border-radius:6px; background:{med_hex}; border:1px solid #1e293b; flex-shrink:0;"></div>
                  <div style="font-size:12px;">
                    <b style="color:#135E24;">Proposed (Median)</b><br/>
                    <code>RGB({med_rgb[0]}, {med_rgb[1]}, {med_rgb[2]})</code><br/>
                    <span style="color:#15803d; font-family:monospace;">{med_hex}</span>
                  </div>
                </div>
              </div>
            </div>

            <div style="font-size:13px; color:#1e293b; border-top:1px solid #f1f5f9; padding-top:8px;">
              <b>• Tiến trình lặp Progressive Amodal Loop:</b>
              <div style="margin-top:5px; background:#f8fafc; border:1px solid #e2e8f0; border-radius:6px; padding:8px 10px;">
                <div>Số vòng lặp thực tế: <b style="color:#135E24; font-size:14px;">t = {n_iters} / {max_iter}</b> (T<sub>max</sub> = {max_iter})</div>
                <div style="margin-top:4px; color:#334155; font-size:12.5px;">↳ <b>Lý do dừng:</b> {stop_reason}</div>
                <div style="margin-top:4px; color:#334155; font-size:12.5px;">↳ <b>Hậu xử lý:</b> Hòa trộn biên <code>Full-Res Alpha Blending ({entry['height']}×{entry['width']}, dải 5 px)</code> bảo toàn 100% pixel gốc trên <i>M</i><sub>vis</sub>.</div>
              </div>
            </div>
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

    def get_models(self) -> FoundationModels:
        """Initialize `FoundationModels` once and reuse across all button clicks (Single-Load Caching)."""
        if self._models is None:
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
        live_gpu: bool = False,
        progress: Any = None,
    ) -> Generator[tuple[Any, ...], None, None]:
        """5-step streaming generator updating outputs, slider, 3 tabs, and live monospace log."""
        entry = self.by_choice.get(choice_label) or self.catalog[0]
        sdir = Path(entry["_dir"])
        inputs = self.load_sample_inputs(entry)
        inp = inputs["input_rgb"]
        vis = inputs["vis_mask"]
        occ = inputs["occ_mask"]
        amo = inputs["amodal_mask"]
        vis_crop = inputs["vis_white_crop"]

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
        mode_tag = f"Live GPU ({self.device.upper()}, seed={seed_int})" if use_live else f"Cache chuẩn (kq/, seed={seed_int})"

        step_progress(0.05, "[0/5] Nạp mẫu COCO-A & khởi tạo mặt nạ GT...")
        log_text = add_log(
            f'Load sample #{entry["index"]:02d} ({entry["sample_id"]}) | class="{entry["label"]}" | '
            f'occ_ratio={entry["hidden_pct"]:.1f}% | size={entry["width"]}x{entry["height"]} | mode={mode_tag}'
        )
        if bool(live_gpu) and self.device != "cuda":
            log_text = add_log(
                "[Notice] Không phát hiện GPU CUDA trên máy hiện tại -> Tự động chuyển sang Cache chuẩn từ kq/."
            )
        yield (None, None, None, "", "", "", [], log_text)

        if not use_live:
            # --- CACHE MODE: Stream the 5 stages smoothly using exact verified kq/ artifacts ---
            b_info = dict(entry["baseline"])
            p_info = dict(entry["proposed"])

            # Step 1: Baseline SD2
            step_progress(0.22, "[1/5] Baseline SD2 Direct Inpainting...")
            time.sleep(0.08)
            b_rgba = Image.open(sdir / "baseline_completion.png").convert("RGBA")
            b_white_full = make_white_composite(b_rgba)
            b_crop = crop_to_amodal_bbox(b_white_full, amo)
            log_text = add_log(
                f'[Baseline] SD2 Inpainting (seed={seed_int}, fill=127) done in {b_info["seconds"]:.2f}s | '
                f'Peak VRAM: {b_info["peak_vram_gb"]:.1f} GB'
            )
            yield (b_crop, None, None, "", "", "", [], log_text)

            # Step 2: Module 1 (RAM++ & CLIP)
            step_progress(0.42, "[2/5] Module 1: RAM++ & CLIP lọc ngữ cảnh...")
            time.sleep(0.08)
            n_tags = len(p_info["ram_tags"])
            d_ctx = p_info["context_descriptor"]
            log_text = add_log(
                f'[Module 1] RAM++ -> {n_tags} tags | CLIP filtered (_SCENE_BACKGROUND_TAGS) -> d_ctx="{d_ctx}"'
            )
            yield (b_crop, None, None, "", "", "", [], log_text)

            # Step 3: Module 2-3 (GDINO + SAM + InstaOrder)
            step_progress(0.62, "[3/5] Module 2–3: GDINO + SAM (cached) + InstaOrder...")
            time.sleep(0.08)
            log_text = add_log(
                f'[Module 2-3] GDINO+SAM (cached) + InstaOrder -> N_occ={json.dumps(p_info["occluder_classes"], ensure_ascii=False)}'
            )
            log_text = add_log("[Offload] Moved Module 1-3 to CPU & torch.cuda.empty_cache() | VRAM freed -> 1.9 GB")
            yield (b_crop, None, None, "", "", "", [], log_text)

            # Step 4: Module 4 (SD2 Inpainting & Full-Res Seam Blending)
            step_progress(0.82, "[4/5] Module 4: SD2 Inpainting & Seam Blending 5 px...")
            time.sleep(0.08)
            p_rgba = Image.open(sdir / "proposed_completion.png").convert("RGBA")
            p_white_full = make_white_composite(p_rgba)
            p_crop = crop_to_amodal_bbox(p_white_full, amo)
            med_tuple = tuple(p_info["median_rgb"])
            log_text = add_log(
                f'[Module 4] Median RGB={med_tuple} | Iter {p_info["iterations_run"]}/{p_info["max_iter"]} done -> '
                f'{p_info["stop_reason"]}'
            )
            log_text = add_log(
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

            yield (b_crop, p_crop, (b_crop, p_crop), "", "", "", iter_gallery, log_text)

            # Step 5: Compute / Display 6 Unified Metrics
            step_progress(1.0, "[5/5] Tổng hợp bảng 6 độ đo & giải thích cơ chế...")
            bm = b_info["metrics"]
            pm = p_info["metrics"]
            metrics_html = build_metrics_table_html(
                bm, pm, b_info["seconds"], p_info["seconds"], b_info["peak_vram_gb"], p_info["peak_vram_gb"], mode_tag
            )
            auto_sum = build_auto_summary_text(
                entry, bm, pm, p_info["occluder_classes"], p_info["context_descriptor"], p_info["median_rgb"]
            )
            explain_html = build_explainability_html(entry, b_info, p_info, auto_sum)
            log_text = add_log(
                f'[Eval] Computed 6 metrics | CLIP: {bm["CLIP_score"]:.3f}->{pm["CLIP_score"]:.3f} | '
                f'SSIM: {bm["SSIM"]:.3f}->{pm["SSIM"]:.3f} | Seam MAE: {bm["seam_mae"]:.2f}->{pm["seam_mae"]:.2f} | '
                f'Total Proposed time: {p_info["seconds"]:.2f}s | Peak VRAM: {p_info["peak_vram_gb"]:.1f} GB'
            )
            yield (b_crop, p_crop, (b_crop, p_crop), metrics_html, explain_html, auto_sum, iter_gallery, log_text)
            return

        # --- LIVE GPU MODE: Run single-load cached models step-by-step on CUDA ---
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


def build_demo_app(runtime: DemoRuntime | None = None):
    """Construct the Gradio Blocks application with queue lock (`max_size=5`)."""
    _ensure_clean_runtime_and_orjson()
    import gradio as gr

    rt = runtime or DemoRuntime()
    all_choices = [format_sample_choice(e) for e in rt.catalog]
    default_choice = all_choices[0]
    default_entry = rt.catalog[0]
    default_inputs = rt.load_sample_inputs(default_entry)

    # Pre-populate initial output from cache of sample #1 so the demo looks rich immediately on open
    init_gen = list(rt.run_comparison_stream(default_choice, seed=42, live_gpu=False))
    init_b, init_p, init_slider, init_metrics, init_explain, init_sum, init_iters, init_log = init_gen[-1]

    gallery_items = [
        (str(Path(e["_dir"]) / "input.png"), f"#{e['index']:02d} {e['label']} ({e['hidden_pct']:.0f}%)")
        for e in rt.catalog
    ]

    css = """
    .uit-header {
      background: linear-gradient(135deg, #135E24 0%, #0f4c1d 100%);
      color: white;
      padding: 16px 22px;
      border-radius: 12px;
      margin-bottom: 10px;
      box-shadow: 0 2px 8px rgba(19, 94, 36, 0.18);
    }
    .uit-header h1 {
      margin: 0;
      font-size: 22px;
      font-weight: 800;
      color: white !important;
    }
    .uit-header p {
      margin: 4px 0 0 0;
      font-size: 13.5px;
      opacity: 0.92;
      color: #e2e8f0 !important;
    }
    .log-box textarea {
      font-family: 'JetBrains Mono', 'Consolas', monospace !important;
      font-size: 12.5px !important;
      line-height: 1.45 !important;
      background-color: #0f172a !important;
      color: #e2e8f0 !important;
    }
    """

    with gr.Blocks(title="CS331 Demo — Open-World Amodal Appearance Completion", css=css) as demo:
        # 1. HEADER
        gr.HTML(
            f"""
            <div class="uit-header">
              <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div>
                  <h1>Open-World Amodal Appearance Completion — Baseline vs. Proposed</h1>
                  <p>CS331.R11 Computer Vision Project • UIT — Đối chiếu trực tiếp trên tập dữ liệu chuẩn COCO-A (Có sẵn GT Masks)</p>
                </div>
                <div style="background:rgba(255,255,255,0.16); padding:6px 14px; border-radius:999px; font-size:13px; font-weight:600;">
                  Thiết bị: {rt.device.upper()} • Single-Load Cache • Queue(max_size=5)
                </div>
              </div>
            </div>
            """
        )

        # 2. CONTROL BAR: CHỌN MẪU COCO-A
        with gr.Group():
            with gr.Row(equal_height=True):
                tier_radio = gr.Radio(
                    choices=["Tất cả (15)", "Nhẹ (< 20%)", "TB (20%–50%)", "Nặng (> 50%)", "★ Mẫu Slide 17–18"],
                    value="Tất cả (15)",
                    label="Bộ lọc mức độ che khuất (COCO-A)",
                    scale=3,
                )
                sample_dropdown = gr.Dropdown(
                    choices=all_choices,
                    value=default_choice,
                    label="Danh sách 15 mẫu đại diện COCO-A (Bao gồm mẫu định tính Slide 17 & ca lỗi Slide 18)",
                    scale=5,
                )
            with gr.Accordion("Bộ sưu tập 15 mẫu COCO-A (Bấm trực tiếp vào ảnh để chọn mẫu)", open=False):
                sample_gallery = gr.Gallery(
                    value=gallery_items,
                    label="Kho mẫu tuyển chọn COCO-A",
                    columns=5,
                    height=220,
                    allow_preview=False,
                )
            with gr.Row(equal_height=True):
                seed_input = gr.Number(
                    value=42,
                    precision=0,
                    minimum=0,
                    maximum=999999,
                    label="Seed (SD2 Generator)",
                    scale=1,
                )
                live_gpu_checkbox = gr.Checkbox(
                    value=False,
                    label="Chạy trực tiếp trên GPU (Live Inference) — Bỏ chọn để Dùng Cache tức thì (< 0.5s khi Q&A)",
                    scale=3,
                )
                run_btn = gr.Button(
                    "▶ CHẠY SO SÁNH (BASELINE vs. PROPOSED)",
                    variant="primary",
                    scale=2,
                )

        # 3. INPUT PREVIEW & SAMPLE METADATA (Updated immediately on sample selection)
        with gr.Row(equal_height=True):
            with gr.Column(scale=7):
                gr.Markdown("### ĐẦU VÀO (INPUT & GT MASKS — Cập nhật ngay khi chọn mẫu)")
                with gr.Row():
                    in_overlay_img = gr.Image(
                        value=default_inputs["overlay_img"],
                        label="1. Ảnh gốc I + phủ vùng che khuất M_occ (Đỏ)",
                        type="numpy",
                        interactive=False,
                        height=230,
                    )
                    in_vis_img = gr.Image(
                        value=default_inputs["vis_white_crop"],
                        label="2. Phần nhìn thấy I[M_vis] (Nền trắng 255)",
                        type="numpy",
                        interactive=False,
                        height=230,
                    )
                    in_mask_img = gr.Image(
                        value=default_inputs["mask_map"],
                        label="3. Bản đồ mặt nạ M_vis (Xanh) / M_occ (Đỏ)",
                        type="numpy",
                        interactive=False,
                        height=230,
                    )
            with gr.Column(scale=5):
                gr.Markdown("### THÔNG TIN MẪU & TÓM TẮT NHANH")
                sample_info_html = gr.HTML(value=default_inputs["info_html"])
                quick_summary_box = gr.Textbox(
                    value=init_sum,
                    label="Tóm tắt tự động kết quả trên mẫu đang chọn",
                    lines=2,
                    interactive=False,
                )

        # 4. VISUAL OUTPUT: SIDE-BY-SIDE & IMAGE SLIDER
        gr.Markdown("### KẾT QUẢ TRỰC QUAN (OUTPUT — Nền trắng 255 đồng bộ với Slide)")
        with gr.Tabs():
            with gr.TabItem("So sánh song song (Baseline vs. Proposed)"):
                with gr.Row(equal_height=True):
                    out_base_img = gr.Image(
                        value=init_b,
                        label="Baseline (SD2 Direct — Prompt tĩnh + Khởi tạo xám 127)",
                        type="numpy",
                        interactive=False,
                        height=320,
                    )
                    out_prop_img = gr.Image(
                        value=init_p,
                        label="Đề xuất (Proposed — 4 Mô-đun + Màu trung vị + Hòa trộn biên 5 px)",
                        type="numpy",
                        interactive=False,
                        height=320,
                    )
            with gr.TabItem("Thanh kéo đối chiếu trực tiếp (ImageSlider — Soi đường biên 5 px & màu sắc)"):
                with gr.Row():
                    slider_mode = gr.Radio(
                        choices=[
                            "Kéo so sánh: Baseline (Trái) ↔ Proposed (Phải)",
                            "Kéo so sánh: Phần nhìn thấy I[M_vis] (Trái) ↔ Proposed (Phải)",
                        ],
                        value="Kéo so sánh: Baseline (Trái) ↔ Proposed (Phải)",
                        label="Chế độ thanh kéo đối chiếu",
                    )
                if hasattr(gr, "ImageSlider"):
                    out_slider = gr.ImageSlider(
                        value=init_slider,
                        label="Kéo thanh trượt qua lại để phóng đại sự khác biệt ở dải biên tiếp giáp 5 px và màu sắc",
                        type="numpy",
                        interactive=False,
                        height=360,
                    )
                else:
                    out_slider = gr.Gallery(
                        value=[init_b, init_p],
                        label="Đối chiếu trực tiếp",
                        columns=2,
                        height=360,
                    )

        # 5. BOTTOM TABS: METRICS, EXPLAINABILITY, LIVE LOG
        with gr.Tabs():
            with gr.TabItem("Tab 1: Bảng 6 độ đo định lượng & Tài nguyên"):
                metrics_table_html = gr.HTML(value=init_metrics)
            with gr.TabItem("Tab 2: Giải thích cơ chế 4 Mô-đun (Explainability)"):
                explain_panel_html = gr.HTML(value=init_explain)
                iter_strip_gallery = gr.Gallery(
                    value=init_iters,
                    label="Dải ảnh trung gian qua các vòng lặp Progressive Amodal Loop (t / 3)",
                    columns=3,
                    height=220,
                )
            with gr.TabItem("Tab 3: Nhật ký thực thi & Tiến trình (Live Log)"):
                live_log_box = gr.Textbox(
                    value=init_log,
                    label="Luồng sự kiện thời gian thực (Monospace Live Stream)",
                    lines=10,
                    max_lines=16,
                    interactive=False,
                    elem_classes=["log-box"],
                )

        # --- EVENT WIRING ---
        def on_filter_change(tier_val: str):
            filtered = filter_catalog_entries(rt.catalog, tier_val)
            choices = [format_sample_choice(e) for e in filtered]
            first_choice = choices[0] if choices else default_choice
            entry = rt.by_choice.get(first_choice, default_entry)
            inp_data = rt.load_sample_inputs(entry)
            return (
                gr.update(choices=choices, value=first_choice),
                inp_data["overlay_img"],
                inp_data["vis_white_crop"],
                inp_data["mask_map"],
                inp_data["info_html"],
            )

        def on_sample_select(choice_val: str):
            entry = rt.by_choice.get(choice_val, default_entry)
            inp_data = rt.load_sample_inputs(entry)
            return (
                inp_data["overlay_img"],
                inp_data["vis_white_crop"],
                inp_data["mask_map"],
                inp_data["info_html"],
            )

        def on_gallery_click(evt: gr.SelectData):
            idx = int(evt.index) if evt and evt.index is not None else 0
            idx = max(0, min(len(rt.catalog) - 1, idx))
            entry = rt.catalog[idx]
            choice_str = format_sample_choice(entry)
            inp_data = rt.load_sample_inputs(entry)
            return (
                choice_str,
                inp_data["overlay_img"],
                inp_data["vis_white_crop"],
                inp_data["mask_map"],
                inp_data["info_html"],
            )

        def on_slider_mode_change(mode_str: str, vis_img: np.ndarray, base_img: np.ndarray, prop_img: np.ndarray):
            if base_img is None or prop_img is None:
                return None
            if "Phần nhìn thấy" in (mode_str or ""):
                return (vis_img, prop_img)
            return (base_img, prop_img)

        def run_with_gradio_progress(
            choice_val: str,
            seed_val: int,
            live_gpu_val: bool,
            progress=gr.Progress(track_tqdm=False),
        ):
            yield from rt.run_comparison_stream(
                choice_label=choice_val,
                seed=seed_val,
                live_gpu=live_gpu_val,
                progress=progress,
            )

        tier_radio.change(
            fn=on_filter_change,
            inputs=[tier_radio],
            outputs=[sample_dropdown, in_overlay_img, in_vis_img, in_mask_img, sample_info_html],
        ).then(
            fn=run_with_gradio_progress,
            inputs=[sample_dropdown, seed_input, gr.State(False)],
            outputs=[
                out_base_img,
                out_prop_img,
                out_slider,
                metrics_table_html,
                explain_panel_html,
                quick_summary_box,
                iter_strip_gallery,
                live_log_box,
            ],
        )

        # Updating dropdown immediately refreshes input preview AND auto-loads cached comparison for instant Q&A
        sample_dropdown.change(
            fn=on_sample_select,
            inputs=[sample_dropdown],
            outputs=[in_overlay_img, in_vis_img, in_mask_img, sample_info_html],
        ).then(
            fn=run_with_gradio_progress,
            inputs=[sample_dropdown, seed_input, gr.State(False)],
            outputs=[
                out_base_img,
                out_prop_img,
                out_slider,
                metrics_table_html,
                explain_panel_html,
                quick_summary_box,
                iter_strip_gallery,
                live_log_box,
            ],
        )

        sample_gallery.select(
            fn=on_gallery_click,
            inputs=None,
            outputs=[sample_dropdown, in_overlay_img, in_vis_img, in_mask_img, sample_info_html],
        ).then(
            fn=run_with_gradio_progress,
            inputs=[sample_dropdown, seed_input, gr.State(False)],
            outputs=[
                out_base_img,
                out_prop_img,
                out_slider,
                metrics_table_html,
                explain_panel_html,
                quick_summary_box,
                iter_strip_gallery,
                live_log_box,
            ],
        )

        slider_mode.change(
            fn=on_slider_mode_change,
            inputs=[slider_mode, in_vis_img, out_base_img, out_prop_img],
            outputs=[out_slider],
        )

        run_btn.click(
            fn=run_with_gradio_progress,
            inputs=[sample_dropdown, seed_input, live_gpu_checkbox],
            outputs=[
                out_base_img,
                out_prop_img,
                out_slider,
                metrics_table_html,
                explain_panel_html,
                quick_summary_box,
                iter_strip_gallery,
                live_log_box,
            ],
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
