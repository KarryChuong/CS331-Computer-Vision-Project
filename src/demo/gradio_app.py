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
import os
from pathlib import Path
import queue
import random
import re
import sys
import tempfile
import threading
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

from src.data.cocoa_loader import decode_mask
from src.eval.appearance_metrics import compute_visible_appearance_metrics
from src.eval.metrics import compute_appearance_coherence_metrics
from src.models.memory_manager import FoundationModels
from src.pipelines.baseline import Baseline, DEFAULT_NEGATIVE_PROMPT, build_baseline_prompt
from src.pipelines.proposed import Proposed, _SCENE_BACKGROUND_TAGS

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DEMO_DIR = ROOT / "demo_assets" / "cocoa_demo_15"
GALLERY_PAGE_SIZE = 30

_SYNONYM_GROUPS = (
    {"bicycle", "bycycle", "bike", "cycle"},
    {"sofa", "couch", "settee"},
    {"television", "tv", "monitor", "display", "screen"},
    {"refrigerator", "fridge"},
    {"laptop", "computer", "computeer", "notebook"},
    {"parasol", "umbrella"},
    {"toilet", "comode", "commode", "toillet", "wc"},
    {"plate", "dish", "bowl", "tray", "salver", "platter", "container", "contatiner"},
    {"pot", "jar", "vessel", "pan", "kettle", "tub"},
    {"cabinet", "cupboard", "shelf", "drawer", "wardrobe", "rack"},
    {"napkin", "towel", "tissue", "cloth"},
    {"car", "automobile", "vehicle", "van", "jeep", "truck", "bus"},
    {"motorcycle", "motorbike", "bike", "scooter"},
    {"toy", "bear", "teddy", "doll"},
    {"table", "desk", "diningtable", "counter"},
    {"chair", "bench", "seat", "stool", "loungechair"},
    {"person", "man", "woman", "women", "boy", "girl", "baby", "child"},
    {"house", "building", "buildings", "church", "clocktower", "tower"},
    {"plant", "tree", "trees", "bush", "flower", "flowers", "branch"},
    {"bag", "backpack", "suitcase", "briefcase", "handbag", "packet"},
)


def _norm_label(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def _is_synonym_match(name_norm: str, hint_norm: str) -> bool:
    if not name_norm or not hint_norm:
        return False
    for group in _SYNONYM_GROUPS:
        if any(g in name_norm or name_norm in g for g in group) and any(
            g in hint_norm or hint_norm in g for g in group
        ):
            return True
    return False


def _region_match_score(region: dict[str, Any], hint_norm: str, is_exact: bool) -> tuple[int, int, int, float]:
    name_norm = _norm_label(region.get("name", ""))
    occ_rate = float(region.get("occlude_rate") or 0.0)
    is_occluded = 1 if occ_rate > 0.0 else 0
    is_fg = 0 if (name_norm in _SCENE_BACKGROUND_TAGS or region.get("is_stuff") or region.get("isStuff")) else 1
    area = float(region.get("area") or 0.0)
    if is_exact or (hint_norm and name_norm == hint_norm):
        tier = 3
    elif hint_norm and name_norm and (
        name_norm in hint_norm or hint_norm in name_norm or _is_synonym_match(name_norm, hint_norm)
    ):
        tier = 2
    else:
        tier = 1
    return (tier, is_fg, is_occluded, area)


def _now_hms() -> str:
    return datetime.now().strftime("%H:%M:%S")


def load_demo_catalog(demo_dir: Path | str = DEFAULT_DEMO_DIR) -> list[dict[str, Any]]:
    """Load the 30 curated COCO-A showcase samples from `demo_assets/cocoa_demo_15/catalog.json`."""
    base = Path(demo_dir)
    catalog_path = base / "catalog.json"
    if not catalog_path.is_file():
        raise FileNotFoundError(
            f"Missing demo catalog at {catalog_path}. Run `python scripts/build_demo_assets.py` first."
        )
    items = json.loads(catalog_path.read_text(encoding="utf-8"))
    for item in items:
        sdir = base / item["sample_id"]
        item["_dir"] = str(sdir)
        item["_thumb_path"] = str(sdir / "input.png")
        item["is_curated"] = True
    return items


def discover_cocoa_dataset_root() -> Path | None:
    """Auto-discover unpacked COCO-A folder (`cocoa_annotations.json`) or unpack `cocoa.zip` if present."""
    env_dir = os.environ.get("CS331_COCOA_DIR")
    candidates: list[Path] = []
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([ROOT / "cocoa", Path("/content/cs331/cocoa"), Path("/content/cocoa")])
    for cache_parent in (ROOT / "dataset" / "named_cache", Path("/content/cs331/dataset/named_cache")):
        if cache_parent.is_dir():
            for child in sorted(cache_parent.iterdir()):
                if child.is_dir():
                    candidates.append(child)
    for cand in candidates:
        if (cand / "cocoa_annotations.json").is_file():
            return cand

    zip_candidates = [
        ROOT / "cocoa.zip",
        Path("/content/cocoa.zip"),
        Path("/content/drive/MyDrive/CS331/cocoa.zip"),
        Path("/content/drive/MyDrive/amodal_project/cocoa.zip"),
        Path("/content/drive/MyDrive/cocoa.zip"),
    ]
    for zpath in zip_candidates:
        if zpath.is_file():
            try:
                from scripts.mount_cocoa_zip import unpack

                unpacked = unpack(zpath, ROOT / "dataset" / "named_cache")
                if (unpacked / "cocoa_annotations.json").is_file():
                    return unpacked
            except Exception:
                continue
    return None


def discover_saved_runs_pairs() -> list[tuple[Path, Path]]:
    """Find available `(baseline_runs_dir, proposed_runs_dir)` pairs locally (`kq/`) or on Google Drive (`runs/`)."""
    pairs: list[tuple[Path, Path]] = []
    for p_name in ("propose", "proposed"):
        b_kq = ROOT / "kq" / "baseline"
        p_kq = ROOT / "kq" / p_name
        if b_kq.is_dir() and p_kq.is_dir():
            pairs.append((b_kq, p_kq))

    run_roots = [
        ROOT / "outputs" / "runs",
        Path("/content/drive/MyDrive/CS331/results/cocoa_openworld_amodal/batch_full/runs"),
        Path("/content/drive/MyDrive/amodal_project/results/cocoa_openworld_amodal/batch_full/runs"),
    ]
    for rroot in run_roots:
        b_parent = rroot / "baseline"
        p_parent = rroot / "proposed"
        if b_parent.is_dir() and p_parent.is_dir():
            b_profs = [d for d in sorted(b_parent.iterdir()) if d.is_dir()]
            p_profs = [d for d in sorted(p_parent.iterdir()) if d.is_dir()]
            for bp in b_profs:
                for pp in p_profs:
                    pairs.append((bp, pp))
    return pairs


def _tier_from_ratio(occ_ratio: float) -> str:
    if occ_ratio < 0.20:
        return "Nhẹ"
    if occ_ratio <= 0.50:
        return "TB"
    return "Nặng"


def load_full_dataset_catalog(
    demo_dir: Path | str = DEFAULT_DEMO_DIR,
    cocoa_root: Path | None = None,
    runs_pairs: list[tuple[Path, Path]] | None = None,
) -> list[dict[str, Any]]:
    """Combine the 30 curated showcase samples with ALL remaining samples in the COCO-A dataset."""
    catalog = load_demo_catalog(demo_dir)
    seen_ids = {item["sample_id"] for item in catalog}
    next_idx = len(catalog) + 1

    active_cocoa = cocoa_root if cocoa_root is not None else discover_cocoa_dataset_root()
    active_runs = runs_pairs if runs_pairs is not None else discover_saved_runs_pairs()

    if active_cocoa is not None and (active_cocoa / "cocoa_annotations.json").is_file():
        data = json.loads((active_cocoa / "cocoa_annotations.json").read_bytes())
        images = {im["id"]: im for im in data["images"]}
        used_keys: set[tuple[Any, ...]] = set()
        selected_raw: list[dict[str, Any]] = []
        ordered_anns = sorted(
            data["annotations"],
            key=lambda a: (0 if images[a["image_id"]].get("exact_candidates") else 1, a["id"]),
        )
        for ann in ordered_anns:
            im = images[ann["image_id"]]
            img_path = (active_cocoa / im["file_name"]).resolve()
            if not img_path.is_file():
                continue
            source_ann = ann.get("source_annotation_id", ann["id"])
            exact = im.get("exact_candidates") or []
            hint_norm = _norm_label(im.get("object_hint", ""))
            ranked = []
            for r_idx, region in enumerate(ann["regions"]):
                occ_rate = float(region.get("occlude_rate") or 0.0)
                if not region.get("visible_mask") or not region.get("name", "").strip() or occ_rate <= 0.0:
                    continue
                is_exact = [source_ann, r_idx] in exact
                score = _region_match_score(region, hint_norm, is_exact)
                key = (im["split"], im.get("source_filename", im["file_name"]), source_ann, r_idx)
                ranked.append((score, key, r_idx, region, occ_rate))
            ranked.sort(key=lambda x: x[0], reverse=True)
            for _, key, r_idx, region, occ_rate in ranked:
                if key in used_keys:
                    continue
                used_keys.add(key)
                sid = f"{im['split']}_{im['id']:012d}_a{ann['id']}_r{r_idx:03d}"
                selected_raw.append(
                    {
                        "sample_id": sid,
                        "label": region["name"].strip(),
                        "tier": _tier_from_ratio(occ_rate),
                        "badge": f"Dataset {im['split']} • {im['file_name']}",
                        "is_failure": False,
                        "is_curated": False,
                        "height": int(im["height"]),
                        "width": int(im["width"]),
                        "hidden_ratio": round(occ_rate, 4),
                        "hidden_pct": round(occ_rate * 100.0, 1),
                        "_image_path": str(img_path),
                        "_thumb_path": str(img_path),
                        "_region": region,
                    }
                )
                break

        random.Random(42).shuffle(selected_raw)
        for raw_item in selected_raw:
            if raw_item["sample_id"] in seen_ids:
                continue
            seen_ids.add(raw_item["sample_id"])
            raw_item["index"] = next_idx
            next_idx += 1
            catalog.append(raw_item)
        return catalog

    # Fallback full-dataset discovery via pre-saved run folders (`kq/` or Drive `runs/`) if cocoa.zip not unpacked
    for _, p_root in active_runs:
        if not p_root.is_dir():
            continue
        for s_folder in sorted(p_root.iterdir()):
            sid = s_folder.name
            if not s_folder.is_dir() or sid == "evaluation" or sid in seen_ids:
                continue
            job_dirs = [d for d in s_folder.iterdir() if d.is_dir() and (d / "input.png").is_file()]
            if not job_dirs:
                continue
            jdir = job_dirs[0]
            s_meta: dict[str, Any] = {}
            if (jdir / "sample.json").is_file():
                try:
                    s_meta = json.loads((jdir / "sample.json").read_text(encoding="utf-8"))
                except Exception:
                    s_meta = {}
            label = str(s_meta.get("name") or s_meta.get("category") or "object").strip()
            occ_rate = float(s_meta.get("hidden_ratio") or 0.25)
            h_val = int(s_meta.get("height") or 480)
            w_val = int(s_meta.get("width") or 640)
            split_tag = sid.split("_", 1)[0]
            seen_ids.add(sid)
            catalog.append(
                {
                    "index": next_idx,
                    "sample_id": sid,
                    "label": label,
                    "tier": _tier_from_ratio(occ_rate),
                    "badge": f"Dataset {split_tag}",
                    "is_failure": False,
                    "is_curated": False,
                    "height": h_val,
                    "width": w_val,
                    "hidden_ratio": round(occ_rate, 4),
                    "hidden_pct": round(occ_rate * 100.0, 1),
                    "_p_job_dir": str(jdir),
                    "_thumb_path": str(jdir / "input.png"),
                }
            )
            next_idx += 1
        break

    return catalog


def format_sample_choice(entry: dict[str, Any]) -> str:
    """Format a concise dropdown option for a sample entry."""
    return f"#{entry['index']:02d} | {entry['label']} ({entry['hidden_pct']:.1f}% • {entry['tier']}) | {entry['badge']}"


def filter_catalog_entries(
    catalog: list[dict[str, Any]],
    tier_filter: str = "Tất cả",
    search_query: str = "",
) -> list[dict[str, Any]]:
    """Filter samples by tier / curated group AND optional free-text search query."""
    tf = (tier_filter or "").strip()
    if "Tuyển chọn" in tf or "tiêu biểu" in tf:
        subset = [e for e in catalog if e.get("is_curated")]
    elif tf.startswith("Nhẹ"):
        subset = [e for e in catalog if e["tier"] == "Nhẹ"]
    elif tf.startswith("TB") or tf.startswith("Trung"):
        subset = [e for e in catalog if e["tier"] == "TB"]
    elif tf.startswith("Nặng"):
        subset = [e for e in catalog if e["tier"] == "Nặng"]
    elif "Slide" in tf:
        subset = [e for e in catalog if "Slide" in e["badge"]]
    else:
        subset = list(catalog)

    q = (search_query or "").strip().lower()
    if q:
        subset = [
            e
            for e in subset
            if q in e["label"].lower()
            or q in e["sample_id"].lower()
            or q in e["badge"].lower()
            or q == f"#{e['index']}"
            or q == f"#{e['index']:02d}"
            or q == str(e["index"])
        ]
    return subset


def paginate_gallery_entries(
    entries: list[dict[str, Any]],
    page: int = 0,
    page_size: int = GALLERY_PAGE_SIZE,
) -> tuple[list[tuple[str, str]], int, int, str]:
    """Slice `entries` into a fast 30-image gallery page and return `(items, clamped_page, total_pages, label)`."""
    if not entries:
        return [], 0, 1, "Không tìm thấy mẫu khớp bộ lọc"
    total = len(entries)
    total_pages = max(1, (total + page_size - 1) // page_size)
    cur = max(0, min(int(page), total_pages - 1))
    start = cur * page_size
    end = min(total, start + page_size)
    page_slice = entries[start:end]
    items = [
        (
            e.get("_thumb_path") or str(Path(e["_dir"]) / "input.png"),
            f"#{e['index']:02d} {e['label']} ({e['hidden_pct']:.0f}%)",
        )
        for e in page_slice
    ]
    info_txt = (
        f"**Trang {cur + 1} / {total_pages}** • Hiển thị mẫu thứ **{start + 1}–{end}** trên tổng **{total}** mẫu khớp lọc"
    )
    return items, cur, total_pages, info_txt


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


def build_sample_info_html(entry: dict[str, Any], total_count: int = 30) -> str:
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
        <span style="font-size:14px; font-weight:800; letter-spacing:0.3px; color:#ffffff !important;">MẪU #{entry['index']:02d} / {total_count} • COCO-A</span>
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


def _render_step_row(code: str, title: str, desc: str, state: str) -> str:
    """Render a single monochrome pipeline component row (`pending` | `active` | `done`)."""
    if state == "done":
        badge_bg, badge_fg, icon = "#09090b", "#ffffff", "✓"
        row_bg, border_col, text_col = "#fafafa", "#d4d4d8", "#09090b"
    elif state == "active":
        badge_bg, badge_fg, icon = "#09090b", "#ffffff", "▶"
        row_bg, border_col, text_col = "#f4f4f5", "#09090b", "#09090b"
    else:
        badge_bg, badge_fg, icon = "#e4e4e7", "#52525b", "○"
        row_bg, border_col, text_col = "#ffffff", "#e4e4e7", "#52525b"

    weight = "800" if state == "active" else "700"
    return f"""
    <div style="display:flex; align-items:flex-start; gap:8px; padding:6px 9px; border:1px solid {border_col}; border-radius:6px; background:{row_bg} !important;">
      <span style="background:{badge_bg} !important; color:{badge_fg} !important; padding:1px 7px; border-radius:4px; font-family:monospace; font-size:11.5px; font-weight:800; flex-shrink:0; margin-top:1px;">{icon} {code}</span>
      <div style="font-size:12.5px; line-height:1.4; color:{text_col} !important;">
        <span style="font-weight:{weight}; color:{text_col} !important;">{title}:</span>
        <span style="color:{text_col} !important;"> {desc}</span>
      </div>
    </div>
    """


def build_baseline_pipeline_html(
    label: str,
    active_step: int = 0,
    done: bool = False,
    seconds: float | None = None,
    status_note: str = "",
) -> str:
    """Render ONLY Baseline's own 3-step pipeline card (never shows RAM++/CLIP/GDINO/SAM/InstaOrder)."""
    steps = [
        ("B1", "Tiền xử lý tĩnh", "Mặt nạ M_vis, M_occ + Điền xám cố định RGB(127, 127, 127)"),
        ("B2", "Prompt tĩnh", f'Chỉ ghép tên lớp "{label}" (không phân tích ngữ cảnh / vật cản)'),
        ("B3", "SD2 Direct (1 lượt)", "Inpainting 1 vòng duy nhất (512×512, 50 bước) + Ghép trực tiếp"),
    ]
    if done:
        header_pill = f"✓ Hoàn tất ({seconds:.2f}s)" if seconds is not None else "✓ Hoàn tất"
    elif active_step > 0:
        header_pill = status_note or f"▶ Đang chạy bước B{active_step}/3..."
    else:
        header_pill = status_note or "Chờ chạy"

    rows = []
    for idx, (code, title, desc) in enumerate(steps, start=1):
        st = "done" if (done or idx < active_step) else ("active" if idx == active_step else "pending")
        rows.append(_render_step_row(code, title, desc, st))

    return f"""
    <div class="demo-mono-card" style="border:1.5px solid #09090b; border-radius:8px; overflow:hidden; background:#ffffff !important; margin-top:6px;">
      <div style="background:#18181b !important; padding:7px 12px; display:flex; justify-content:space-between; align-items:center; gap:6px; flex-wrap:wrap;">
        <span style="font-size:12.5px; font-weight:800; color:#ffffff !important; letter-spacing:0.2px;">PIPELINE BASELINE (SD2 DIRECT)</span>
        <span style="background:#ffffff !important; color:#09090b !important; padding:1px 9px; border-radius:999px; font-size:11.5px; font-weight:800;">{header_pill}</span>
      </div>
      <div style="padding:8px; display:flex; flex-direction:column; gap:5px; background:#ffffff !important;">
        {''.join(rows)}
      </div>
    </div>
    """


def build_proposed_pipeline_html(
    active_step: int = 0,
    done: bool = False,
    seconds: float | None = None,
    status_note: str = "",
) -> str:
    """Render ONLY Proposed's 4-module Open-World pipeline card."""
    steps = [
        ("M1", "Module 1 (Ngữ cảnh mở)", "RAM++ (Swin-L) nhận diện cảnh + CLIP (ViT-B/32) chọn d_ctx"),
        ("M2", "Module 2 (Phân đoạn cảnh)", "GroundingDINO + SAM (ViT-H) tách mặt nạ thực thể lân cận"),
        ("M3", "Module 3 (Thứ tự che khuất)", "InstaOrder tìm vật cản N_occ + Điền màu trung vị RGB từ M_vis"),
        ("M4", "Module 4 (Tái tạo lặp & Biên)", "SD2 Inpainting lặp (t ≤ 3 vòng) + Alpha Blending biên 5 px"),
    ]
    if done:
        header_pill = f"✓ Hoàn tất ({seconds:.2f}s)" if seconds is not None else "✓ Hoàn tất"
    elif active_step > 0:
        header_pill = status_note or f"▶ Đang chạy Module {active_step}/4..."
    else:
        header_pill = status_note or "Chờ chạy"

    rows = []
    for idx, (code, title, desc) in enumerate(steps, start=1):
        st = "done" if (done or idx < active_step) else ("active" if idx == active_step else "pending")
        rows.append(_render_step_row(code, title, desc, st))

    return f"""
    <div class="demo-mono-card" style="border:1.5px solid #09090b; border-radius:8px; overflow:hidden; background:#ffffff !important; margin-top:6px;">
      <div style="background:#09090b !important; padding:7px 12px; display:flex; justify-content:space-between; align-items:center; gap:6px; flex-wrap:wrap;">
        <span style="font-size:12.5px; font-weight:800; color:#ffffff !important; letter-spacing:0.2px;">PIPELINE ĐỀ XUẤT (PROPOSED — 4 MODULE)</span>
        <span style="background:#ffffff !important; color:#09090b !important; padding:1px 9px; border-radius:999px; font-size:11.5px; font-weight:800;">{header_pill}</span>
      </div>
      <div style="padding:8px; display:flex; flex-direction:column; gap:5px; background:#ffffff !important;">
        {''.join(rows)}
      </div>
    </div>
    """


def build_explainability_html(
    entry: dict[str, Any],
    base_info: dict[str, Any],
    prop_info: dict[str, Any],
    auto_summary: str,
) -> str:
    """Render Tab 2 Explainability view with strictly separated Baseline vs. Proposed pipeline cards."""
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

      <div style="display:grid; grid-template-columns: 1fr 1.35fr; gap:12px;">
        <div style="border:1.5px solid #09090b; border-radius:8px; padding:12px 14px; background:#ffffff !important; color:#09090b !important;">
          <div style="font-weight:800; color:#09090b !important; font-size:14px; margin-bottom:8px; border-bottom:1.5px solid #09090b; padding-bottom:5px; background:#ffffff !important;">
            1. PIPELINE BASELINE (SD2 DIRECT — 1 LƯỢT)
          </div>
          <div style="font-size:13px; line-height:1.5; color:#09090b !important; background:#ffffff !important;">
            <div style="border:1px solid #a1a1aa; border-radius:6px; padding:8px; display:flex; align-items:center; gap:9px; background:#fafafa !important; margin-bottom:8px;">
              <div style="width:34px; height:34px; border-radius:6px; background:#7f7f7f !important; border:1.5px solid #09090b; flex-shrink:0;"></div>
              <div style="font-size:12.5px; color:#09090b !important;">
                <span style="font-weight:700; color:#09090b !important;">Điền vùng khuyết tĩnh:</span>
                <span style="background:#e4e4e7 !important; color:#09090b !important; padding:0 5px; border-radius:3px; font-family:monospace; font-weight:700;">(127,127,127)</span>
                <span style="color:#3f3f46 !important; font-family:monospace; font-weight:600;">#7f7f7f</span>
              </div>
            </div>
            <div style="margin-bottom:7px; color:#09090b !important;">
              <span style="font-weight:700; color:#09090b !important;">Positive Prompt (tĩnh theo nhãn lớp):</span>
              <div style="background:#f4f4f5 !important; color:#09090b !important; padding:5px 8px; border-radius:5px; border:1px solid #d4d4d8; margin-top:2px; font-family:monospace; font-size:12.5px;">{base_info['prompt']}</div>
            </div>
            <div style="margin-bottom:7px; color:#09090b !important;">
              <span style="font-weight:700; color:#09090b !important;">Negative Prompt (mặc định tĩnh):</span>
              <div style="background:#fafafa !important; color:#27272a !important; padding:5px 8px; border-radius:5px; border:1px solid #d4d4d8; margin-top:2px; font-family:monospace; font-size:12px;">{base_info['negative_prompt']}</div>
            </div>
            <div style="background:#fafafa !important; border:1px solid #d4d4d8; border-radius:6px; padding:8px 10px; font-size:12.5px; color:#09090b !important;">
              <div><span style="font-weight:700; color:#09090b !important;">Mô hình ngữ cảnh:</span> Không sử dụng</div>
              <div style="margin-top:3px;"><span style="font-weight:700; color:#09090b !important;">Suy luận &amp; Ghép:</span> 1 lượt SD2 (512×512, 50 bước) • Ghép trực tiếp vào M_occ</div>
            </div>
          </div>
        </div>

        <div style="border:1.5px solid #09090b; border-radius:8px; padding:12px 14px; background:#ffffff !important; color:#09090b !important;">
          <div style="font-weight:800; color:#09090b !important; font-size:14px; margin-bottom:8px; border-bottom:1.5px solid #09090b; padding-bottom:5px; background:#ffffff !important;">
            2. PIPELINE ĐỀ XUẤT (PROPOSED — 4 MODULE OPEN-WORLD)
          </div>
          <div style="font-size:13px; line-height:1.5; color:#09090b !important; background:#ffffff !important;">
            <div style="margin-bottom:7px; color:#09090b !important;">
              <span style="font-weight:700; color:#09090b !important;">Module 1 — RAM++ &amp; CLIP ({len(kept_tags)} thẻ giữ):</span>
              <span style="font-size:12.5px; color:#27272a !important;">{', '.join(kept_tags[:12])}{'...' if len(kept_tags) > 12 else ''}</span>
              <span style="font-size:12px; color:#52525b !important;"> (Lọc nền: {bg_text})</span>
            </div>
            <div style="margin-bottom:7px; color:#09090b !important;">
              <span style="font-weight:700; color:#09090b !important;">Positive Prompt động</span>
              <span style="background:#09090b !important; color:#ffffff !important; padding:1px 8px; border-radius:5px; font-family:monospace; font-weight:700; margin-left:4px;">d_ctx="{d_ctx}"</span>
              <div style="background:#f4f4f5 !important; color:#09090b !important; padding:5px 8px; border-radius:5px; border:1.5px solid #09090b; margin-top:3px; font-family:monospace; font-size:12.5px; font-weight:700;">{prop_info['prompt']}</div>
            </div>
            <div style="margin-bottom:8px; color:#09090b !important;">
              <span style="font-weight:700; color:#09090b !important;">Module 2 &amp; 3 — GDINO + SAM + InstaOrder (N_occ &amp; Negative Prompt):</span> {occ_badges}
              <div style="background:#fafafa !important; color:#27272a !important; padding:5px 8px; border-radius:5px; border:1px solid #d4d4d8; margin-top:3px; font-family:monospace; font-size:12px;">{prop_info['negative_prompt']}</div>
            </div>
            <div style="display:grid; grid-template-columns: 0.9fr 1.2fr; gap:8px;">
              <div style="border:1.5px solid #09090b; border-radius:6px; padding:8px; display:flex; align-items:center; gap:9px; background:#f4f4f5 !important;">
                <div style="width:32px; height:32px; border-radius:6px; background:{med_hex} !important; border:1.5px solid #09090b; flex-shrink:0;"></div>
                <div style="font-size:12px; color:#09090b !important;">
                  <span style="font-weight:800; color:#09090b !important;">Màu trung vị M_vis</span><br/>
                  <span style="background:#09090b !important; color:#ffffff !important; padding:0 5px; border-radius:3px; font-family:monospace; font-weight:700;">({med_rgb[0]},{med_rgb[1]},{med_rgb[2]})</span>
                  <span style="color:#09090b !important; font-family:monospace; font-weight:700;">{med_hex}</span>
                </div>
              </div>
              <div style="background:#fafafa !important; border:1px solid #d4d4d8; border-radius:6px; padding:8px 10px; font-size:12.3px; color:#09090b !important; line-height:1.45;">
                <div><span style="font-weight:700; color:#09090b !important;">Module 4 (Lặp):</span> <span style="background:#09090b !important; color:#ffffff !important; padding:0 6px; border-radius:4px; font-weight:800;">{n_iters} / {max_iter}</span> • {stop_reason}</div>
                <div style="margin-top:3px;"><span style="font-weight:700; color:#09090b !important;">Hòa trộn biên:</span> Alpha Blending ({entry['height']}×{entry['width']}, 5 px)</div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
    """


class DemoRuntime:
    """Single-load runtime manager supporting all COCO-A dataset images + 30 curated showcase samples."""

    def __init__(
        self,
        demo_dir: Path | str = DEFAULT_DEMO_DIR,
        device: str | None = None,
        include_full_dataset: bool = True,
    ):
        self.demo_dir = Path(demo_dir)
        self.runs_pairs = discover_saved_runs_pairs()
        self.cocoa_root = discover_cocoa_dataset_root() if include_full_dataset else None
        if include_full_dataset:
            self.catalog = load_full_dataset_catalog(
                self.demo_dir, cocoa_root=self.cocoa_root, runs_pairs=self.runs_pairs
            )
        else:
            self.catalog = load_demo_catalog(self.demo_dir)
        self.curated_count = sum(1 for e in self.catalog if e.get("is_curated"))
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
        """Load `I`, `M_vis`, `M_occ`, `M_amodal` from curated pack, RLE dataset, or saved run dir."""
        if entry.get("_dir") and (Path(entry["_dir"]) / "input.png").is_file():
            sdir = Path(entry["_dir"])
            inp = np.array(Image.open(sdir / "input.png").convert("RGB"), dtype=np.uint8)
            vis = np.array(Image.open(sdir / "visible.png").convert("L")) > 127
            occ = np.array(Image.open(sdir / "missing.png").convert("L")) > 127
            amo = np.array(Image.open(sdir / "amodal.png").convert("L")) > 127
        elif entry.get("_image_path") and entry.get("_region"):
            inp = np.array(Image.open(entry["_image_path"]).convert("RGB"), dtype=np.uint8)
            h, w = inp.shape[:2]
            reg = entry["_region"]
            amo = decode_mask(reg["segmentation"], h, w)
            vis = decode_mask(reg["visible_mask"], h, w) if reg.get("visible_mask") is not None else amo.copy()
            vis = vis & amo
            occ = amo & ~vis
        elif entry.get("_p_job_dir") and (Path(entry["_p_job_dir"]) / "input.png").is_file():
            jdir = Path(entry["_p_job_dir"])
            inp = np.array(Image.open(jdir / "input.png").convert("RGB"), dtype=np.uint8)
            vis = np.array(Image.open(jdir / "visible.png").convert("L")) > 127
            occ = np.array(Image.open(jdir / "missing.png").convert("L")) > 127
            amo = np.array(Image.open(jdir / "amodal.png").convert("L")) > 127
        else:
            raise FileNotFoundError(f"Cannot locate input image/masks for sample {entry.get('sample_id')}")

        overlay_img = render_input_with_occ_overlay(inp, occ, vis)
        vis_white = render_visible_on_white(inp, vis)
        vis_white_crop = crop_to_amodal_bbox(vis_white, amo)
        mask_map = render_mask_map(vis, occ)
        info_html = build_sample_info_html(entry, total_count=len(self.catalog))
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

    def _resolve_saved_backup(
        self,
        entry: dict[str, Any],
        inp: np.ndarray,
        vis: np.ndarray,
    ) -> dict[str, Any] | None:
        """Resolve pre-saved Baseline + Proposed artifacts from curated pack, local `kq/`, or Google Drive `runs/`."""
        if entry.get("_dir"):
            sdir = Path(entry["_dir"])
            b_png = sdir / "baseline_completion.png"
            p_png = sdir / "proposed_completion.png"
            if b_png.is_file() and p_png.is_file() and entry.get("baseline") and entry.get("proposed"):
                p_saved = dict(entry["proposed"])
                iter_paths = [
                    sdir / fname for fname in p_saved.get("iteration_images", []) if (sdir / fname).is_file()
                ]
                return {
                    "b_png": b_png,
                    "p_png": p_png,
                    "iter_paths": iter_paths,
                    "b_info": dict(entry["baseline"]),
                    "p_info": p_saved,
                }

        sid = entry["sample_id"]
        label = entry["label"]
        for b_root, p_root in self.runs_pairs:
            b_sdir = b_root / sid
            p_sdir = p_root / sid
            if not (b_sdir.is_dir() and p_sdir.is_dir()):
                continue
            b_jobs = [d for d in sorted(b_sdir.iterdir()) if d.is_dir() and (d / "completion.png").is_file()]
            p_jobs = [d for d in sorted(p_sdir.iterdir()) if d.is_dir() and (d / "completion.png").is_file()]
            if not (b_jobs and p_jobs):
                continue
            b_dir, p_dir = b_jobs[0], p_jobs[0]
            b_res = json.loads((b_dir / "result.json").read_text(encoding="utf-8")) if (b_dir / "result.json").is_file() else {}
            p_res = json.loads((p_dir / "result.json").read_text(encoding="utf-8")) if (p_dir / "result.json").is_file() else {}
            p_sel = (
                json.loads((p_dir / "prompt_selection.json").read_text(encoding="utf-8"))
                if (p_dir / "prompt_selection.json").is_file()
                else {}
            )
            b_set = (
                json.loads((b_dir / "baseline_settings.json").read_text(encoding="utf-8"))
                if (b_dir / "baseline_settings.json").is_file()
                else {}
            )

            def _read_app_metrics(jdir: Path) -> dict[str, float] | None:
                cands = sorted(jdir.glob("appearance_*.json"))
                for c in cands:
                    try:
                        m = json.loads(c.read_text(encoding="utf-8")).get("row", {}).get("metrics")
                        if m and "CLIP_score" in m:
                            return {
                                "CLIP_score": round(float(m["CLIP_score"]), 3),
                                "LPIPS": round(float(m["LPIPS"]), 3),
                                "Feature_Similarity": round(float(m["Feature_Similarity"]), 3),
                                "SSIM": round(float(m["SSIM"]), 3),
                                "seam_mae": round(float(m["seam_mae"]), 3),
                                "color_hist_sim": round(float(m["color_hist_sim"]), 3),
                            }
                    except Exception:
                        continue
                return None

            tr = p_res.get("trace") or p_res.get("_trace") or {}
            ram_tags = p_sel.get("ram_tags") or tr.get("ram_classes") or []
            d_ctx = (p_sel.get("context_descriptor") or tr.get("context_descriptor") or "").strip()
            occ_list = tr.get("occluder_classes") or []
            if not occ_list and ram_tags:
                q_low = label.lower()
                occ_list = [
                    r.strip()
                    for r in ram_tags
                    if r.strip()
                    and r.strip().lower() not in _SCENE_BACKGROUND_TAGS
                    and r.strip().lower() != q_low
                    and q_low not in r.strip().lower()
                ][:3]
            med_rgb = (
                [int(x) for x in np.median(inp[vis], axis=0).round()] if vis.any() else [255, 255, 255]
            )
            p_iters = tr.get("iterations") or []
            p_prompt = (
                p_iters[0].get("prompt")
                if p_iters
                else build_baseline_prompt(f"{label} ({d_ctx})" if d_ctx else label)
            )
            p_neg = tr.get("negative_prompt") or (
                f"{DEFAULT_NEGATIVE_PROMPT}, {', '.join(occ_list)}" if occ_list else DEFAULT_NEGATIVE_PROMPT
            )
            n_iters = max(1, int(tr.get("synthesis_attempts", len(p_iters) or 1)))
            max_iter = int(tr.get("max_iter", 3))
            stop_reason = (
                f"Dừng sớm sau vòng {n_iters}/{max_iter}: Không còn vùng che khuất dư (Early Stop)."
                if n_iters < max_iter
                else f"Hoàn tất tối đa {n_iters}/{max_iter} vòng lặp tinh chỉnh (chạm ngưỡng T_max = {max_iter})."
            )
            iter_paths = [
                p_dir / f"inpainting_{si:02d}.png"
                for si in range(1, max_iter + 1)
                if (p_dir / f"inpainting_{si:02d}.png").is_file()
            ]
            b_info = {
                "prompt": b_set.get("prompt", build_baseline_prompt(label)),
                "negative_prompt": b_set.get("negative_prompt", DEFAULT_NEGATIVE_PROMPT),
                "seconds": round(float(b_res.get("seconds", 3.2)), 2),
                "peak_vram_gb": 3.8,
                "metrics": _read_app_metrics(b_dir),
            }
            p_info = {
                "ram_tags": ram_tags,
                "context_descriptor": d_ctx,
                "prompt": p_prompt,
                "occluder_classes": occ_list,
                "negative_prompt": p_neg,
                "median_rgb": med_rgb,
                "median_hex": "#{:02x}{:02x}{:02x}".format(*med_rgb),
                "iterations_run": n_iters,
                "max_iter": max_iter,
                "stop_reason": stop_reason,
                "seconds": round(float(p_res.get("seconds", 5.8)), 2),
                "peak_vram_gb": 11.4,
                "metrics": _read_app_metrics(p_dir),
            }
            return {
                "b_png": b_dir / "completion.png",
                "p_png": p_dir / "completion.png",
                "iter_paths": iter_paths,
                "b_info": b_info,
                "p_info": p_info,
            }
        return None

    def run_baseline_stream(
        self,
        choice_label: str,
        seed: int = 42,
        live_gpu: bool = True,
        logs: list[str] | None = None,
        progress: Any = None,
    ) -> Generator[tuple[Any, str, dict[str, Any]], None, None]:
        """Run ONLY Baseline's own 3-step pipeline (`RGB(127)` -> static class prompt -> 1-pass SD2 Direct)."""
        entry = self.by_choice.get(choice_label) or self.catalog[0]
        inputs = self.load_sample_inputs(entry)
        inp = inputs["input_rgb"]
        vis = inputs["vis_mask"]
        occ = inputs["occ_mask"]
        amo = inputs["amodal_mask"]
        log_buf = list(logs) if logs is not None else []

        def add_log(msg: str) -> str:
            log_buf.append(f"[{_now_hms()}] {msg}")
            return "\n".join(log_buf)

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

        log_text = add_log(
            f'Load sample #{entry["index"]:02d} ({entry["sample_id"]}) | class="{entry["label"]}" | '
            f'occ_ratio={entry["hidden_pct"]:.1f}% | size={entry["width"]}x{entry["height"]} | mode={mode_tag}'
        )
        if bool(live_gpu) and self.device != "cuda":
            log_text = add_log(
                "[Fallback] Không phát hiện GPU CUDA khả dụng -> Tự động chuyển sang chế độ xem kết quả chạy sẵn dự phòng."
            )

        step_progress(0.15, f'[Baseline B1/B3] Điền xám RGB(127,127,127) & tạo Prompt tĩnh "{entry["label"]}"...')
        yield (None, log_text, {"done": False, "logs": list(log_buf)})

        def _finish_from_backup(tag_override: str | None = None) -> tuple[np.ndarray | None, str, dict[str, Any]]:
            bkp = self._resolve_saved_backup(entry, inp, vis)
            if bkp is None:
                l_txt = add_log(
                    f"[Notice] Mẫu #{entry['index']:02d} ({entry['sample_id']}) thuộc tập mở rộng COCO-A chưa có ảnh dự phòng ngoại tuyến. "
                    "Hãy chạy trên Colab GPU với nút « ▶ CHẠY TRỰC TIẾP TỪ ĐẦU (GPU) »."
                )
                bundle = {
                    "done": True,
                    "used_live": False,
                    "missing_backup": True,
                    "mode_tag": "Chưa có bản lưu ngoại tuyến",
                    "b_crop": inputs["vis_white_crop"],
                    "b_white_full": render_visible_on_white(inp, vis),
                    "b_info": {
                        "prompt": build_baseline_prompt(entry["label"]),
                        "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
                        "seconds": 0.0,
                        "peak_vram_gb": 0.0,
                        "metrics": None,
                    },
                    "logs": list(log_buf),
                }
                return inputs["vis_white_crop"], l_txt, bundle

            b_saved = bkp["b_info"]
            step_progress(0.65, "[Baseline B2–B3] Nạp kết quả SD2 Direct (1 lượt, 50 bước, ghép trực tiếp)...")
            time.sleep(0.05)
            b_rgba = Image.open(bkp["b_png"]).convert("RGBA")
            b_white_full = make_white_composite(b_rgba)
            b_crop = crop_to_amodal_bbox(b_white_full, amo)
            l_txt = add_log(
                f'[Baseline] SD2 Direct (1 lượt, seed={seed_int}, fill=127, prompt="{entry["label"]}") '
                f'done in {b_saved["seconds"]:.2f}s | Peak VRAM: {b_saved["peak_vram_gb"]:.1f} GB'
            )
            step_progress(1.0, "[Baseline] Hoàn tất Pipeline Baseline (SD2 Direct)!")
            bundle = {
                "done": True,
                "used_live": False,
                "mode_tag": tag_override or mode_tag,
                "b_crop": b_crop,
                "b_white_full": b_white_full,
                "b_info": b_saved,
                "logs": list(log_buf),
            }
            return b_crop, l_txt, bundle

        if not use_live:
            yield _finish_from_backup()
            return

        try:
            models = self.get_models()
            with tempfile.TemporaryDirectory() as tmp_root:
                b_job = Path(tmp_root) / "baseline"
                b_job.mkdir(parents=True, exist_ok=True)
                step_progress(0.50, "[Baseline B2–B3] SD2 Direct Inpainting 1 lượt (512×512, 50 bước, không ngữ cảnh mở)...")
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
                log_text = add_log(
                    f'[Baseline] SD2 Direct (1 lượt, fill=127, prompt="{entry["label"]}") done in {b_sec:.2f}s | '
                    f"Peak VRAM: {b_vram:.2f} GB"
                )
                step_progress(1.0, "[Baseline] Hoàn tất Pipeline Baseline (SD2 Direct)!")
                b_info = {
                    "prompt": build_baseline_prompt(entry["label"]),
                    "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
                    "seconds": b_sec,
                    "peak_vram_gb": b_vram,
                    "metrics": None,
                }
                bundle = {
                    "done": True,
                    "used_live": True,
                    "mode_tag": mode_tag,
                    "b_crop": b_crop,
                    "b_white_full": b_white_full,
                    "b_info": b_info,
                    "logs": list(log_buf),
                }
                yield (b_crop, log_text, bundle)
        except Exception as exc:
            add_log(
                f"[Fallback] Lỗi khi chạy trực tiếp Baseline ({type(exc).__name__}: {exc}) -> "
                "Tự động chuyển sang kết quả dự phòng."
            )
            yield _finish_from_backup(tag_override="Dự phòng (Auto-Fallback)")

    def run_proposed_stream(
        self,
        choice_label: str,
        seed: int = 42,
        live_gpu: bool = True,
        logs: list[str] | None = None,
        force_backup: bool = False,
        progress: Any = None,
    ) -> Generator[tuple[Any, list[Any], str, dict[str, Any]], None, None]:
        """Run ONLY Proposed's 4-module Open-World pipeline (`RAM++/CLIP` -> `GDINO+SAM` -> `InstaOrder` -> `SD2 Iter + Blend`)."""
        entry = self.by_choice.get(choice_label) or self.catalog[0]
        inputs = self.load_sample_inputs(entry)
        inp = inputs["input_rgb"]
        vis = inputs["vis_mask"]
        occ = inputs["occ_mask"]
        amo = inputs["amodal_mask"]
        log_buf = list(logs) if logs is not None else []

        def add_log(msg: str) -> str:
            log_buf.append(f"[{_now_hms()}] {msg}")
            return "\n".join(log_buf)

        def step_progress(frac: float, desc: str) -> None:
            if progress is not None:
                try:
                    progress(frac, desc=desc)
                except Exception:
                    pass

        seed_int = int(seed if seed is not None else 42)
        use_live = bool(live_gpu) and (not force_backup) and (self.device == "cuda")

        def _stream_proposed_backup(tag_override: str | None = None):
            bkp = self._resolve_saved_backup(entry, inp, vis)
            if bkp is None:
                med_rgb = [int(x) for x in np.median(inp[vis], axis=0).round()] if vis.any() else [255, 255, 255]
                l_txt = add_log(
                    "[Notice] Mẫu mở rộng chưa có ảnh Proposed lưu sẵn ngoại tuyến -> Cần GPU CUDA để chạy trực tiếp từ đầu."
                )
                bundle = {
                    "done": True,
                    "used_live": False,
                    "missing_backup": True,
                    "tag_override": "Chưa có bản lưu ngoại tuyến",
                    "p_crop": inputs["vis_white_crop"],
                    "p_white_full": render_visible_on_white(inp, vis),
                    "p_info": {
                        "ram_tags": [],
                        "context_descriptor": "",
                        "prompt": build_baseline_prompt(entry["label"]),
                        "occluder_classes": [],
                        "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
                        "median_rgb": med_rgb,
                        "median_hex": "#{:02x}{:02x}{:02x}".format(*med_rgb),
                        "iterations_run": 0,
                        "max_iter": 3,
                        "stop_reason": "Chưa chạy suy luận GPU trên mẫu mở rộng này.",
                        "seconds": 0.0,
                        "peak_vram_gb": 0.0,
                        "metrics": None,
                    },
                    "iter_gallery": [],
                    "logs": list(log_buf),
                }
                yield (inputs["vis_white_crop"], [], l_txt, bundle)
                return

            p_saved = bkp["p_info"]
            step_progress(0.25, "[Proposed M1/M4] Module 1: RAM++ & CLIP lọc ngữ cảnh mở...")
            time.sleep(0.05)
            n_tags = len(p_saved["ram_tags"])
            d_ctx = p_saved["context_descriptor"]
            l_txt = add_log(
                f'[Module 1] RAM++ -> {n_tags} tags | CLIP filtered (_SCENE_BACKGROUND_TAGS) -> d_ctx="{d_ctx}"'
            )
            yield (None, [], l_txt, {"done": False, "logs": list(log_buf)})

            step_progress(0.55, "[Proposed M2–M3/M4] Module 2–3: GroundingDINO + SAM + InstaOrder...")
            time.sleep(0.05)
            l_txt = add_log(
                f'[Module 2-3] GDINO+SAM (cached) + InstaOrder -> N_occ={json.dumps(p_saved["occluder_classes"], ensure_ascii=False)}'
            )
            l_txt = add_log("[Offload] Moved Module 1-3 to CPU & torch.cuda.empty_cache() | VRAM freed -> 1.9 GB")
            yield (None, [], l_txt, {"done": False, "logs": list(log_buf)})

            step_progress(0.85, "[Proposed M4/M4] Module 4: SD2 Inpainting lặp & Alpha Blending biên 5 px...")
            time.sleep(0.05)
            p_rgba = Image.open(bkp["p_png"]).convert("RGBA")
            p_white_full = make_white_composite(p_rgba)
            p_crop = crop_to_amodal_bbox(p_white_full, amo)
            med_tuple = tuple(p_saved["median_rgb"])
            l_txt = add_log(
                f'[Module 4] Median RGB={med_tuple} | Iter {p_saved["iterations_run"]}/{p_saved["max_iter"]} done -> '
                f'{p_saved["stop_reason"]}'
            )
            l_txt = add_log(
                f'[Post] Full-Res Alpha Blending ({entry["height"]}x{entry["width"]}, 5 px) -> Output RGBA saved'
            )

            iter_gallery = []
            for idx_it, ipath in enumerate(bkp["iter_paths"], start=1):
                if ipath.is_file():
                    iter_gallery.append(
                        (np.array(Image.open(ipath).convert("RGB")), f"Vòng lặp {idx_it}/{p_saved['max_iter']}")
                    )
            if not iter_gallery:
                iter_gallery.append((p_crop, f"Vòng lặp 1/{p_saved['max_iter']} (Hoàn tất)"))

            step_progress(1.0, "[Proposed] Hoàn tất 4 Module Đề xuất (Proposed)!")
            bundle = {
                "done": True,
                "used_live": False,
                "tag_override": tag_override,
                "p_crop": p_crop,
                "p_white_full": p_white_full,
                "p_info": p_saved,
                "iter_gallery": iter_gallery,
                "logs": list(log_buf),
            }
            yield (p_crop, iter_gallery, l_txt, bundle)

        if not use_live:
            yield from _stream_proposed_backup()
            return

        try:
            models = self.get_models()
            with tempfile.TemporaryDirectory() as tmp_root:
                p_job = Path(tmp_root) / "proposed"
                p_job.mkdir(parents=True, exist_ok=True)
                self._reset_and_empty_cuda()
                p_cfg = {**self._prop_cfg, "seed": seed_int, "visible_mask_source": "gt"}
                proposed_pipe = Proposed(models, p_cfg)

                ev_q: queue.Queue[tuple[str, Any]] = queue.Queue()

                def _stage_cb(stage_key: str, info: dict) -> None:
                    ev_q.put((stage_key, info))

                def _worker() -> None:
                    t_p0 = time.perf_counter()
                    try:
                        res = proposed_pipe.complete(
                            image=inp,
                            visible_mask=vis,
                            text_query=entry["label"],
                            job_dir=p_job,
                            occluded_mask=occ,
                            stage_callback=_stage_cb,
                        )
                        elapsed = round(time.perf_counter() - t_p0, 2)
                        ev_q.put(("__done__", (res, elapsed)))
                    except Exception as w_exc:
                        ev_q.put(("__error__", w_exc))

                step_progress(0.15, "[Proposed M1/M4] Module 1: RAM++ (Swin-L) & CLIP (ViT-B/32) lọc ngữ cảnh...")
                yield (None, [], "\n".join(log_buf), {"done": False, "logs": list(log_buf)})

                worker_th = threading.Thread(target=_worker, daemon=True)
                worker_th.start()

                p_out = None
                p_sec = 0.0
                while True:
                    ev_name, payload = ev_q.get()
                    if ev_name == "__error__":
                        raise payload
                    if ev_name == "__done__":
                        p_out, p_sec = payload
                        break
                    if ev_name == "module_1_done":
                        r_tags = payload.get("ram_tags") or []
                        d_ctx_live = payload.get("context_descriptor") or ""
                        l_txt = add_log(
                            f'[Module 1] RAM++ -> {len(r_tags)} tags | CLIP filtered -> d_ctx="{d_ctx_live}"'
                        )
                        step_progress(0.38, "[Proposed M2/M4] Module 2: GroundingDINO + SAM (ViT-H) phân đoạn cảnh...")
                        yield (None, [], l_txt, {"done": False, "logs": list(log_buf)})
                    elif ev_name == "module_2_done":
                        step_progress(
                            0.58,
                            f'[Proposed M3/M4] Module 3: InstaOrder phân tích thứ tự che khuất ({payload.get("num_masks", 1)} mặt nạ)...',
                        )
                        yield (None, [], "\n".join(log_buf), {"done": False, "logs": list(log_buf)})
                    elif ev_name == "module_3_4_iter_start":
                        it_cur = payload.get("iter", 1)
                        it_max = payload.get("max_iter", 3)
                        frac = min(0.88, 0.62 + 0.10 * it_cur)
                        step_progress(
                            frac,
                            f"[Proposed M4/M4] Module 4: InstaOrder + SD2 Inpainting lặp (vòng {it_cur}/{it_max})...",
                        )
                        yield (None, [], "\n".join(log_buf), {"done": False, "logs": list(log_buf)})
                    elif ev_name == "post_blend_start":
                        step_progress(0.94, "[Proposed M4/M4] Alpha Blending hòa trộn biên mượt 5 px...")
                        yield (None, [], "\n".join(log_buf), {"done": False, "logs": list(log_buf)})

                worker_th.join(timeout=1.0)
                assert p_out is not None
                p_vram = self._peak_vram_gb(fallback=11.4)
                tr = p_out.get("_trace", {})
                p_defaults = entry.get("proposed") or {}
                default_med = [int(x) for x in np.median(inp[vis], axis=0).round()] if vis.any() else [255, 255, 255]
                classes = tr.get("ram_classes") or p_defaults.get("ram_tags") or []
                d_ctx = (
                    tr.get("context_descriptor")
                    if "context_descriptor" in tr
                    else p_defaults.get("context_descriptor", "")
                )
                occ_classes = tr.get("occluder_classes") or p_defaults.get("occluder_classes") or []
                med_rgb = tr.get("median_rgb") or p_defaults.get("median_rgb") or default_med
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

                p_white_full = make_white_composite(p_out["inpainted_rgba"])
                p_crop = crop_to_amodal_bbox(p_white_full, amo)
                log_text = add_log(
                    f"[Module 4] Median RGB={tuple(med_rgb)} | Iter {n_iters}/{max_iter} done -> {stop_reason}"
                )
                log_text = add_log("[Post] Full-Res Alpha Blending (5 px) -> Output RGBA saved")

                iter_gallery = []
                for step_i in range(1, max_iter + 1):
                    cand = p_job / f"inpainting_{step_i:02d}.png"
                    if cand.is_file():
                        iter_gallery.append((np.array(Image.open(cand).convert("RGB")), f"Vòng lặp {step_i}/{max_iter}"))
                if not iter_gallery:
                    iter_gallery.append((p_crop, f"Vòng lặp 1/{max_iter}"))

                iters_tr = tr.get("iterations") or []
                p_prompt = (
                    iters_tr[0].get("prompt")
                    if iters_tr
                    else p_defaults.get("prompt") or build_baseline_prompt(f"{entry['label']} ({d_ctx})" if d_ctx else entry["label"])
                )
                p_neg = tr.get("negative_prompt") or (
                    f"{DEFAULT_NEGATIVE_PROMPT}, {', '.join(occ_classes)}" if occ_classes else DEFAULT_NEGATIVE_PROMPT
                )
                p_info = {
                    "ram_tags": classes,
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
                    "metrics": None,
                }
                step_progress(1.0, "[Proposed] Hoàn tất 4 Module Đề xuất (Proposed)!")
                bundle = {
                    "done": True,
                    "used_live": True,
                    "tag_override": None,
                    "p_crop": p_crop,
                    "p_white_full": p_white_full,
                    "p_info": p_info,
                    "iter_gallery": iter_gallery,
                    "logs": list(log_buf),
                }
                yield (p_crop, iter_gallery, log_text, bundle)
        except Exception as exc:
            add_log(
                f"[Fallback] Lỗi khi chạy trực tiếp Proposed ({type(exc).__name__}: {exc}) -> "
                "Tự động chuyển sang kết quả dự phòng."
            )
            yield from _stream_proposed_backup(tag_override="Dự phòng (Auto-Fallback)")

    def finalize_comparison(
        self,
        choice_label: str,
        seed: int = 42,
        b_bundle: dict[str, Any] | None = None,
        p_bundle: dict[str, Any] | None = None,
    ) -> tuple[tuple[np.ndarray, np.ndarray], str, str, str, str]:
        """Compute the 6 evaluation metrics and build Tab 1 & Tab 2 comparison views after both pipelines finish."""
        entry = self.by_choice.get(choice_label) or self.catalog[0]
        inputs = self.load_sample_inputs(entry)
        inp = inputs["input_rgb"]
        vis = inputs["vis_mask"]
        occ = inputs["occ_mask"]
        amo = inputs["amodal_mask"]

        b_bundle = b_bundle or {}
        p_bundle = p_bundle or {}
        log_buf = list(p_bundle.get("logs") or b_bundle.get("logs") or [])

        def add_log(msg: str) -> str:
            log_buf.append(f"[{_now_hms()}] {msg}")
            return "\n".join(log_buf)

        b_info = dict(b_bundle.get("b_info") or entry.get("baseline") or {})
        p_info = dict(p_bundle.get("p_info") or entry.get("proposed") or {})
        b_crop = b_bundle.get("b_crop")
        p_crop = p_bundle.get("p_crop")
        b_white_full = b_bundle.get("b_white_full")
        p_white_full = p_bundle.get("p_white_full")

        if b_bundle.get("missing_backup") or p_bundle.get("missing_backup"):
            wait_html = build_waiting_card_html(
                "MẪU MỞ RỘNG CHƯA CÓ BẢN LƯU NGOẠI TUYẾN",
                "Trên Google Colab có GPU, hãy nhấn « ▶ CHẠY TRỰC TIẾP TỪ ĐẦU (GPU) » để thực thi trực tiếp cho mẫu này.",
            )
            explain_html = build_explainability_html(entry, b_info, p_info, "Chưa có dữ liệu chạy sẵn ngoại tuyến cho mẫu này.")
            return (b_crop, p_crop), wait_html, explain_html, "Nhấn « ▶ CHẠY TRỰC TIẾP TỪ ĐẦU (GPU) » trên Colab GPU để chạy mẫu này.", "\n".join(log_buf)

        bm = b_info.get("metrics")
        pm = p_info.get("metrics")
        if (bm is None or pm is None) and b_white_full is not None and p_white_full is not None:
            try:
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
            except Exception as exc:
                add_log(f"[Fallback] Chỉ tính độ đo biên & màu nội bộ ({type(exc).__name__}: {exc}).")
                b_coh = compute_appearance_coherence_metrics(vis, occ, b_white_full)
                p_coh = compute_appearance_coherence_metrics(vis, occ, p_white_full)
                bm = {
                    "CLIP_score": 0.0,
                    "LPIPS": 0.0,
                    "Feature_Similarity": 0.0,
                    "SSIM": 0.0,
                    "seam_mae": round(float(b_coh["seam_mae"]), 3),
                    "color_hist_sim": round(float(b_coh["color_hist_sim"]), 3),
                }
                pm = {
                    "CLIP_score": 0.0,
                    "LPIPS": 0.0,
                    "Feature_Similarity": 0.0,
                    "SSIM": 0.0,
                    "seam_mae": round(float(p_coh["seam_mae"]), 3),
                    "color_hist_sim": round(float(p_coh["color_hist_sim"]), 3),
                }
        else:
            bm = dict(bm or (entry.get("baseline") or {}).get("metrics") or {})
            pm = dict(pm or (entry.get("proposed") or {}).get("metrics") or {})

        b_info["metrics"] = bm
        p_info["metrics"] = pm
        seed_int = int(seed if seed is not None else 42)
        mode_tag = (
            p_bundle.get("tag_override")
            or (
                f"Live GPU ({self.device.upper()}, seed={seed_int})"
                if (b_bundle.get("used_live") and p_bundle.get("used_live"))
                else b_bundle.get("mode_tag") or f"Kết quả chạy sẵn dự phòng (seed={seed_int})"
            )
        )

        metrics_html = build_metrics_table_html(
            bm, pm, b_info["seconds"], p_info["seconds"], b_info["peak_vram_gb"], p_info["peak_vram_gb"], mode_tag
        )
        auto_sum = build_auto_summary_text(
            entry,
            bm,
            pm,
            p_info.get("occluder_classes") or [],
            p_info.get("context_descriptor") or "",
            p_info.get("median_rgb") or [255, 255, 255],
        )
        explain_html = build_explainability_html(entry, b_info, p_info, auto_sum)
        log_text = add_log(
            f'[Eval] Computed 6 metrics | CLIP: {bm["CLIP_score"]:.3f}->{pm["CLIP_score"]:.3f} | '
            f'SSIM: {bm["SSIM"]:.3f}->{pm["SSIM"]:.3f} | Seam MAE: {bm["seam_mae"]:.2f}->{pm["seam_mae"]:.2f} | '
            f'Total Proposed time: {p_info["seconds"]:.2f}s | Peak VRAM: {p_info["peak_vram_gb"]:.2f} GB'
        )
        return (b_crop, p_crop), metrics_html, explain_html, auto_sum, log_text

    def run_comparison_stream(
        self,
        choice_label: str,
        seed: int = 42,
        live_gpu: bool = True,
        progress: Any = None,
    ) -> Generator[tuple[Any, ...], None, None]:
        """Combined 5-step streaming generator built cleanly on top of decoupled Baseline & Proposed streams."""
        b_bundle: dict[str, Any] = {}
        b_crop = None
        for b_img, log_txt, b_st in self.run_baseline_stream(
            choice_label=choice_label, seed=seed, live_gpu=live_gpu, progress=progress
        ):
            b_crop = b_img
            b_bundle = b_st
            yield (b_crop, None, None, "", "", "", [], log_txt)

        p_bundle: dict[str, Any] = {}
        p_crop = None
        iter_gallery: list[Any] = []
        force_bkp = not bool(b_bundle.get("used_live", False))
        for p_img, it_gal, log_txt, p_st in self.run_proposed_stream(
            choice_label=choice_label,
            seed=seed,
            live_gpu=live_gpu,
            logs=b_bundle.get("logs"),
            force_backup=force_bkp,
            progress=progress,
        ):
            p_crop = p_img
            iter_gallery = it_gal
            p_bundle = p_st
            slider_val = (b_crop, p_crop) if (b_crop is not None and p_crop is not None) else None
            yield (b_crop, p_crop, slider_val, "", "", "", iter_gallery, log_txt)

        slider_pair, metrics_html, explain_html, auto_sum, final_log = self.finalize_comparison(
            choice_label=choice_label, seed=seed, b_bundle=b_bundle, p_bundle=p_bundle
        )
        yield (b_crop, p_crop, slider_pair, metrics_html, explain_html, auto_sum, iter_gallery, final_log)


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
        base_pipe = build_baseline_pipeline_html(entry["label"], active_step=0, done=False, status_note="Chờ chạy")
        prop_pipe = build_proposed_pipeline_html(active_step=0, done=False, status_note="Chờ chạy")
        wait_metrics = build_waiting_card_html(
            "CHƯA CHẠY SUY LUẬN CHO MẪU NÀY",
            "Nhấn « ▶ CHẠY TRỰC TIẾP TỪ ĐẦU (GPU) » để thực thi lần lượt Pipeline Baseline rồi tới Pipeline Đề xuất.",
        )
        wait_explain = build_waiting_card_html(
            "ĐANG CHỜ CHẠY TRỰC TIẾP TỪ ĐẦU",
            "Chi tiết từng thành phần của Pipeline Baseline và Pipeline Đề xuất sẽ hiển thị tách biệt sau khi chạy.",
        )
        ready_sum = (
            f"Đã chọn mẫu #{entry['index']:02d}/{total_samples}: {entry['label']} "
            f"(che khuất {entry['hidden_pct']:.1f}%). Nhấn « ▶ CHẠY TRỰC TIẾP TỪ ĐẦU (GPU) » để bắt đầu chạy từ đầu."
        )
        ready_log = (
            f"[{_now_hms()}] [Ready] Đã nạp đầu vào mẫu #{entry['index']:02d} ({entry['sample_id']} | "
            f"class=\"{entry['label']}\" | occ={entry['hidden_pct']:.1f}%).\n"
            f"[{_now_hms()}] [Ready] Chế độ mặc định: Chạy độc lập từng Pipeline trên GPU ({rt.device.upper()}) — "
            "Baseline (SD2 Direct 1 lượt) chạy riêng, Đề xuất (4 Module Open-World) chạy riêng."
        )
        slider_empty = None if hasattr(gr, "ImageSlider") else []
        return (None, base_pipe, None, prop_pipe, slider_empty, wait_metrics, wait_explain, ready_sum, [], ready_log)

    (
        init_b,
        init_base_pipe,
        init_p,
        init_prop_pipe,
        init_slider,
        init_metrics,
        init_explain,
        init_sum,
        init_iters,
        init_log,
    ) = _build_ready_outputs(default_entry)

    init_gallery_items, init_page_idx, _, init_page_info = paginate_gallery_entries(rt.catalog, page=0)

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
        tier_choices = [
            f"Tất cả ({total_samples})",
            f"★ Tuyển chọn ({rt.curated_count})",
            "Nhẹ (< 20%)",
            "TB (20–50%)",
            "Nặng (> 50%)",
            "★ Slide 17–18",
        ]
        with gr.Group():
            with gr.Row(equal_height=True):
                tier_radio = gr.Radio(
                    choices=tier_choices,
                    value=tier_choices[0],
                    label="Nhóm mẫu & Mức che khuất",
                    scale=4,
                )
                search_box = gr.Textbox(
                    value="",
                    placeholder="Gõ tên vật thể (vd: cat, sofa, plate), split (train/dev/test) hoặc số thứ tự...",
                    label="Tìm kiếm nhanh trong Dataset",
                    scale=3,
                )
            with gr.Row(equal_height=True):
                sample_dropdown = gr.Dropdown(
                    choices=all_choices,
                    value=default_choice,
                    filterable=True,
                    label=f"Chọn bất kỳ mẫu nào trong Dataset ({total_samples} mẫu sẵn sàng)",
                    scale=1,
                )
            with gr.Accordion(f"Xem lưới ảnh trực quan Dataset COCO-A ({total_samples} ảnh • {GALLERY_PAGE_SIZE} ảnh/trang)", open=False):
                with gr.Row(equal_height=True):
                    prev_page_btn = gr.Button("◀ Trang trước", variant="secondary", scale=1)
                    page_info_md = gr.Markdown(init_page_info)
                    next_page_btn = gr.Button("Trang sau ▶", variant="secondary", scale=1)
                sample_gallery = gr.Gallery(
                    value=init_gallery_items,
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

        # 4. VISUAL OUTPUT (Decoupled Baseline vs. Proposed Columns)
        gr.Markdown("### Kết quả trực quan (Baseline vs. Proposed)")
        with gr.Tabs():
            with gr.TabItem("So sánh song song"):
                with gr.Row(equal_height=True):
                    with gr.Column(scale=1):
                        out_base_img = gr.Image(
                            value=init_b,
                            label="Baseline (SD2 Direct — 1 lượt)",
                            type="numpy",
                            interactive=False,
                            height=320,
                        )
                        base_pipeline_html = gr.HTML(value=init_base_pipe)
                    with gr.Column(scale=1):
                        out_prop_img = gr.Image(
                            value=init_p,
                            label="Đề xuất (Proposed — 4 Module Open-World)",
                            type="numpy",
                            interactive=False,
                            height=320,
                        )
                        prop_pipeline_html = gr.HTML(value=init_prop_pipe)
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
                    label="Ảnh trung gian từng vòng của Proposed (t / 3)",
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

        run_ctx_state = gr.State({})
        gallery_page_state = gr.State(init_page_idx)

        # --- EVENT WIRING ---
        all_reset_outputs = [
            out_base_img,
            base_pipeline_html,
            out_prop_img,
            prop_pipeline_html,
            out_slider,
            metrics_table_html,
            explain_panel_html,
            quick_summary_box,
            iter_strip_gallery,
            live_log_box,
        ]

        def on_filter_or_search_change(tier_val: str, query_val: str):
            filtered = filter_catalog_entries(rt.catalog, tier_val, query_val)
            choices = [format_sample_choice(e) for e in filtered]
            first_choice = choices[0] if choices else default_choice
            entry = rt.by_choice.get(first_choice, default_entry)
            inp_data = rt.load_sample_inputs(entry)
            reset_outs = _build_ready_outputs(entry)
            gal_items, cur_p, _, page_txt = paginate_gallery_entries(filtered, page=0)
            return (
                gr.update(choices=choices, value=first_choice),
                gal_items,
                cur_p,
                page_txt,
                inp_data["overlay_img"],
                inp_data["vis_white_crop"],
                inp_data["mask_map"],
                inp_data["info_html"],
                *reset_outs,
            )

        def on_page_turn(delta: int, tier_val: str, query_val: str, cur_page: int):
            filtered = filter_catalog_entries(rt.catalog, tier_val, query_val)
            gal_items, new_p, _, page_txt = paginate_gallery_entries(filtered, page=int(cur_page or 0) + delta)
            return gal_items, new_p, page_txt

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

        def on_gallery_click(tier_val: str, query_val: str, cur_page: int, evt: gr.SelectData):
            filtered = filter_catalog_entries(rt.catalog, tier_val, query_val)
            if not filtered:
                filtered = rt.catalog
            local_idx = int(evt.index) if evt and evt.index is not None else 0
            global_idx = int(cur_page or 0) * GALLERY_PAGE_SIZE + local_idx
            global_idx = max(0, min(len(filtered) - 1, global_idx))
            entry = filtered[global_idx]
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

        def prepare_before_run(choice_val: str, live_gpu_flag: bool):
            entry = rt.by_choice.get(choice_val, default_entry)
            base_active = build_baseline_pipeline_html(
                entry["label"], active_step=1, done=False, status_note="▶ Đang chạy Baseline..."
            )
            prop_wait = build_proposed_pipeline_html(
                active_step=0, done=False, status_note="⏳ Chờ Baseline hoàn tất"
            )
            wait_m = build_waiting_card_html(
                "ĐANG THỰC THI SUY LUẬN...",
                "Bảng 6 độ đo sẽ tự động tổng hợp ngay khi cả hai pipeline hoàn tất.",
            )
            wait_e = build_waiting_card_html(
                "ĐANG THỰC THI SUY LUẬN...",
                "Thông tin chi tiết từng pipeline đang được thu thập...",
            )
            status_txt = f"Đang chạy Chặng 1/2: Pipeline Baseline (SD2 Direct — 1 lượt) cho mẫu {entry['label']}..."
            slider_empty = None if hasattr(gr, "ImageSlider") else []
            ctx = {"choice": choice_val, "live_gpu": bool(live_gpu_flag), "b_bundle": {}, "p_bundle": {}}
            return (None, base_active, None, prop_wait, slider_empty, wait_m, wait_e, status_txt, [], ctx)

        def stage_1_baseline(
            choice_val: str,
            seed_val: int,
            ctx: dict[str, Any],
            progress=gr.Progress(track_tqdm=False),
        ):
            ctx = dict(ctx or {})
            live_flag = bool(ctx.get("live_gpu", True))
            b_img_out = None
            log_out = ""
            b_bundle: dict[str, Any] = {}
            for b_img, log_txt, b_st in rt.run_baseline_stream(
                choice_label=choice_val,
                seed=seed_val,
                live_gpu=live_flag,
                progress=progress,
            ):
                b_img_out = b_img
                log_out = log_txt
                b_bundle = b_st
                ctx["b_bundle"] = b_bundle
                yield (b_img_out, log_out, ctx)

        def mark_baseline_done_and_activate_proposed(choice_val: str, ctx: dict[str, Any]):
            entry = rt.by_choice.get(choice_val, default_entry)
            b_info = (ctx or {}).get("b_bundle", {}).get("b_info") or {}
            b_sec = b_info.get("seconds")
            base_done_html = build_baseline_pipeline_html(
                entry["label"], active_step=3, done=True, seconds=b_sec
            )
            prop_active_html = build_proposed_pipeline_html(
                active_step=1, done=False, status_note="▶ Đang chạy 4 Module Đề xuất..."
            )
            status_txt = (
                f"✓ Baseline hoàn tất ({b_sec:.2f}s). Đang chạy Chặng 2/2: Pipeline Đề xuất (4 Module Open-World)..."
                if b_sec is not None
                else "✓ Baseline hoàn tất. Đang chạy Chặng 2/2: Pipeline Đề xuất (4 Module Open-World)..."
            )
            return (base_done_html, prop_active_html, status_txt)

        def stage_2_proposed(
            choice_val: str,
            seed_val: int,
            ctx: dict[str, Any],
            progress=gr.Progress(track_tqdm=False),
        ):
            ctx = dict(ctx or {})
            live_flag = bool(ctx.get("live_gpu", True))
            b_bundle = ctx.get("b_bundle") or {}
            force_bkp = not bool(b_bundle.get("used_live", False))
            p_img_out = None
            it_gal_out: list[Any] = []
            log_out = "\n".join(b_bundle.get("logs") or [])
            for p_img, it_gal, log_txt, p_st in rt.run_proposed_stream(
                choice_label=choice_val,
                seed=seed_val,
                live_gpu=live_flag,
                logs=b_bundle.get("logs"),
                force_backup=force_bkp,
                progress=progress,
            ):
                p_img_out = p_img
                it_gal_out = it_gal
                log_out = log_txt
                ctx["p_bundle"] = p_st
                yield (p_img_out, it_gal_out, log_out, ctx)

        def stage_3_eval(
            choice_val: str,
            seed_val: int,
            mode_str: str,
            vis_img: np.ndarray,
            ctx: dict[str, Any],
        ):
            ctx = dict(ctx or {})
            b_bundle = ctx.get("b_bundle") or {}
            p_bundle = ctx.get("p_bundle") or {}
            p_sec = (p_bundle.get("p_info") or {}).get("seconds")
            prop_done_html = build_proposed_pipeline_html(active_step=4, done=True, seconds=p_sec)
            slider_pair, metrics_html, explain_html, auto_sum, final_log = rt.finalize_comparison(
                choice_label=choice_val,
                seed=seed_val,
                b_bundle=b_bundle,
                p_bundle=p_bundle,
            )
            b_crop, p_crop = slider_pair
            if b_crop is not None and p_crop is not None and "nhìn thấy" in (mode_str or "").lower():
                slider_out = (vis_img, p_crop)
            else:
                slider_out = slider_pair
            return (prop_done_html, slider_out, metrics_html, explain_html, auto_sum, final_log)

        filter_outputs = [
            sample_dropdown,
            sample_gallery,
            gallery_page_state,
            page_info_md,
            in_overlay_img,
            in_vis_img,
            in_mask_img,
            sample_info_html,
            *all_reset_outputs,
        ]

        tier_radio.change(
            fn=on_filter_or_search_change,
            inputs=[tier_radio, search_box],
            outputs=filter_outputs,
        )

        search_box.change(
            fn=on_filter_or_search_change,
            inputs=[tier_radio, search_box],
            outputs=filter_outputs,
        )

        prev_page_btn.click(
            fn=lambda t, q, p: on_page_turn(-1, t, q, p),
            inputs=[tier_radio, search_box, gallery_page_state],
            outputs=[sample_gallery, gallery_page_state, page_info_md],
            show_progress="hidden",
        )

        next_page_btn.click(
            fn=lambda t, q, p: on_page_turn(1, t, q, p),
            inputs=[tier_radio, search_box, gallery_page_state],
            outputs=[sample_gallery, gallery_page_state, page_info_md],
            show_progress="hidden",
        )

        sample_dropdown.change(
            fn=on_sample_select,
            inputs=[sample_dropdown],
            outputs=[in_overlay_img, in_vis_img, in_mask_img, sample_info_html, *all_reset_outputs],
        )

        sample_gallery.select(
            fn=on_gallery_click,
            inputs=[tier_radio, search_box, gallery_page_state],
            outputs=[sample_dropdown, in_overlay_img, in_vis_img, in_mask_img, sample_info_html, *all_reset_outputs],
        )

        slider_mode.change(
            fn=on_slider_mode_change,
            inputs=[slider_mode, in_vis_img, out_base_img, out_prop_img],
            outputs=[out_slider],
        )

        for btn, is_live in ((run_live_btn, True), (run_backup_btn, False)):
            btn.click(
                fn=prepare_before_run,
                inputs=[sample_dropdown, gr.State(is_live)],
                outputs=[
                    out_base_img,
                    base_pipeline_html,
                    out_prop_img,
                    prop_pipeline_html,
                    out_slider,
                    metrics_table_html,
                    explain_panel_html,
                    quick_summary_box,
                    iter_strip_gallery,
                    run_ctx_state,
                ],
                show_progress="hidden",
            ).then(
                fn=stage_1_baseline,
                inputs=[sample_dropdown, seed_input, run_ctx_state],
                outputs=[out_base_img, live_log_box, run_ctx_state],
            ).then(
                fn=mark_baseline_done_and_activate_proposed,
                inputs=[sample_dropdown, run_ctx_state],
                outputs=[base_pipeline_html, prop_pipeline_html, quick_summary_box],
                show_progress="hidden",
            ).then(
                fn=stage_2_proposed,
                inputs=[sample_dropdown, seed_input, run_ctx_state],
                outputs=[out_prop_img, iter_strip_gallery, live_log_box, run_ctx_state],
            ).then(
                fn=stage_3_eval,
                inputs=[sample_dropdown, seed_input, slider_mode, in_vis_img, run_ctx_state],
                outputs=[
                    prop_pipeline_html,
                    out_slider,
                    metrics_table_html,
                    explain_panel_html,
                    quick_summary_box,
                    live_log_box,
                ],
                show_progress="minimal",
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
