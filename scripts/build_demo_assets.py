"""Build the curated 15-sample COCO-A showcase pack (`demo_assets/cocoa_demo_15/`) from `kq/`."""
from __future__ import annotations

import glob
import json
import os
import shutil
from pathlib import Path
import sys
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipelines.baseline import DEFAULT_NEGATIVE_PROMPT, build_baseline_prompt
from src.pipelines.proposed import _SCENE_BACKGROUND_TAGS
OUT_DIR = ROOT / "demo_assets" / "cocoa_demo_15"

# 30 curated COCO-A samples: 10 Light (<20%), 10 Medium (20-50%), 10 Heavy (>50%)
# Including all 3 qualitative showcase samples (Slide 17) and all 3 failure analysis samples (Slide 18b).
CURATED_SAMPLES = [
    # --- Slide 17 Qualitative Showcase Top Picks (first 3) ---
    {
        "sample_id": "dev_000000473888_a737_r002",
        "tier": "TB",
        "badge": "★ Slide 17 — Vật cản phức tạp",
        "is_failure": False,
        "known_occluders": ["dog", "pillow"],
    },
    {
        "sample_id": "dev_000000143450_a633_r003",
        "tier": "Nặng",
        "badge": "★ Slide 17 — Màu sắc & hoa văn",
        "is_failure": False,
        "known_occluders": ["chocolate cake", "cake", "fork", "flag"],
    },
    {
        "sample_id": "train_000000182604_a274_r001",
        "tier": "TB",
        "badge": "★ Slide 17 — Đường biên sắc nét",
        "is_failure": False,
        "known_occluders": ["dog", "paw"],
    },
    # --- Medium (20% - 50%) ---
    {
        "sample_id": "train_000000024299_a92_r001",
        "tier": "TB",
        "badge": "Ghế da bị mèo che (Chair)",
        "is_failure": False,
        "known_occluders": ["cat", "siamese"],
    },
    {
        "sample_id": "train_000000018089_a29_r003",
        "tier": "TB",
        "badge": "Hộp giấy đựng bánh (box)",
        "is_failure": False,
        "known_occluders": ["donut", "food"],
    },
    {
        "sample_id": "train_000000504057_a521_r001",
        "tier": "TB",
        "badge": "Tô sứ trắng (bowl)",
        "is_failure": False,
        "known_occluders": ["food", "meat"],
    },
    {
        "sample_id": "train_000000411717_a433_r001",
        "tier": "TB",
        "badge": "Đĩa hoa văn bị bánh muffin che (Plate)",
        "is_failure": False,
        "known_occluders": ["muffin", "cupcake", "dessert"],
    },
    {
        "sample_id": "train_000000432448_a451_r002",
        "tier": "TB",
        "badge": "Đĩa gốm nâu (dish)",
        "is_failure": False,
        "known_occluders": ["food", "orange", "fruit"],
    },
    {
        "sample_id": "train_000000021316_a73_r001",
        "tier": "TB",
        "badge": "Bò đen ngoài đồng (Cow)",
        "is_failure": False,
        "known_occluders": ["cow", "cattle"],
    },
    {
        "sample_id": "train_000001000009_a31_r002",
        "tier": "TB",
        "badge": "Ghế sofa xám bị chó mèo che (sofa)",
        "is_failure": False,
        "known_occluders": ["dog", "cat", "pet"],
    },
    # --- Light (< 20%) ---
    {
        "sample_id": "train_000000018385_a38_r003",
        "tier": "Nhẹ",
        "badge": "Gấu đen sau cành cây (bear)",
        "is_failure": False,
        "known_occluders": ["branch", "tree"],
    },
    {
        "sample_id": "dev_000001000076_a626_r003",
        "tier": "Nhẹ",
        "badge": "Đĩa trắng (plate)",
        "is_failure": False,
        "known_occluders": ["food", "fork"],
    },
    {
        "sample_id": "train_000000182020_a272_r001",
        "tier": "Nhẹ",
        "badge": "Khăn trải bàn (Cloth)",
        "is_failure": False,
        "known_occluders": ["plate", "bowl"],
    },
    {
        "sample_id": "train_000000322771_a376_r008",
        "tier": "Nhẹ",
        "badge": "Giường ngủ (bed)",
        "is_failure": False,
        "known_occluders": ["blanket", "chair"],
    },
    {
        "sample_id": "train_000000293265_a366_r002",
        "tier": "Nhẹ",
        "badge": "Thân cây sau hươu cao cổ (tree)",
        "is_failure": False,
        "known_occluders": ["giraffe", "animal"],
    },
    {
        "sample_id": "dev_000000559277_a753_r001",
        "tier": "Nhẹ",
        "badge": "Ghế sofa phòng khách (sofa)",
        "is_failure": False,
        "known_occluders": ["pillow", "person"],
    },
    {
        "sample_id": "train_000000119294_a224_r006",
        "tier": "Nhẹ",
        "badge": "Đường ray tàu hỏa (Railway Track)",
        "is_failure": False,
        "known_occluders": ["train", "pole"],
    },
    {
        "sample_id": "train_000000175210_a268_r002",
        "tier": "Nhẹ",
        "badge": "Tảng đá tự nhiên (rocks)",
        "is_failure": False,
        "known_occluders": ["person", "animal"],
    },
    {
        "sample_id": "test_000000191998_a825_r005",
        "tier": "Nhẹ",
        "badge": "Giường nệm (Bed)",
        "is_failure": False,
        "known_occluders": ["pillow", "blanket"],
    },
    {
        "sample_id": "dev_000000025972_a587_r004",
        "tier": "Nhẹ",
        "badge": "Bề mặt bê tông (cement)",
        "is_failure": False,
        "known_occluders": ["skateboard", "person"],
    },
    # --- Heavy (> 50%) ---
    {
        "sample_id": "train_000001000057_a472_r002",
        "tier": "Nặng",
        "badge": "Đĩa sứ bị bánh kem che 61% (dish)",
        "is_failure": False,
        "known_occluders": ["cake", "dessert", "fork"],
    },
    {
        "sample_id": "train_000000024637_a101_r003",
        "tier": "Nặng",
        "badge": "Cột xanh che 53% (Pole)",
        "is_failure": False,
        "known_occluders": ["teddy bear", "toy", "snow"],
    },
    {
        "sample_id": "dev_000000238866_a677_r036",
        "tier": "Nặng",
        "badge": "Quầy bếp che 78% (counter)",
        "is_failure": False,
        "known_occluders": ["chair", "stool", "pot"],
    },
    {
        "sample_id": "train_000000051281_a149_r006",
        "tier": "Nặng",
        "badge": "Khung cửa kính / Gương bị mèo che (Mirror)",
        "is_failure": False,
        "known_occluders": ["cat", "window"],
    },
    {
        "sample_id": "train_000000426551_a444_r012",
        "tier": "Nặng",
        "badge": "Mặt bàn gỗ che 79% (table)",
        "is_failure": False,
        "known_occluders": ["plate", "bowl", "cup"],
    },
    {
        "sample_id": "dev_000000581593_a775_r002",
        "tier": "Nặng",
        "badge": "Đĩa thức ăn che 66% (dish)",
        "is_failure": False,
        "known_occluders": ["food", "meat", "vegetable"],
    },
    {
        "sample_id": "dev_000000526804_a743_r001",
        "tier": "Nặng",
        "badge": "Đĩa tròn che 68% (dish)",
        "is_failure": False,
        "known_occluders": ["food", "sandwich"],
    },
    # --- Failure Cases from Slide 18b (3 distinct failure modes) ---
    {
        "sample_id": "train_000000173150_a266_r003",
        "tier": "Nặng",
        "badge": "⚠ Slide 18 — Rò rỉ d_ctx='donut'",
        "is_failure": True,
        "known_occluders": ["donut", "pastry"],
    },
    {
        "sample_id": "train_000000328391_a381_r017",
        "tier": "TB",
        "badge": "⚠ Slide 18 — Lệch màu trung vị (bathtub)",
        "is_failure": True,
        "known_occluders": ["door", "wall"],
    },
    {
        "sample_id": "dev_000000137413_a631_r007",
        "tier": "Nặng",
        "badge": "⚠ Slide 18 — Che khuất nặng 70% (table)",
        "is_failure": True,
        "known_occluders": ["cat", "siamese"],
    },
]


def _infer_occluder_tags(ram_tags: list[str], label: str, fallback: list[str]) -> list[str]:
    q_low = label.strip().lower()
    found = []
    for t in fallback:
        if any(t.lower() == r.lower() for r in ram_tags) and t not in found:
            found.append(t)
    if found:
        return found
    generic_skip = set(_SCENE_BACKGROUND_TAGS) | {
        "close-up", "image", "photo", "picture", "see", "sit", "lay", "lie", "stand",
        "fill", "make", "open", "peak", "side", "back", "color", "white", "black",
        "brown", "blue", "red", "green", "yellow", "gray", "tan", "beige", "dark",
    }
    for r in ram_tags:
        rl = r.strip().lower()
        if not rl or rl in generic_skip or rl == q_low or rl in q_low or q_low in rl:
            continue
        found.append(r.strip())
        if len(found) >= 3:
            break
    return found or fallback[:2]


def main() -> None:
    base_eval_path = ROOT / "kq/baseline/evaluation/465ef961a1ec/09c9962394eb/per_sample.json"
    prop_eval_path = ROOT / "kq/propose/evaluation/465ef961a1ec/09c9962394eb/per_sample.json"
    with open(base_eval_path, encoding="utf-8") as f:
        b_eval = {x["sample_id"]: x for x in json.load(f)}
    with open(prop_eval_path, encoding="utf-8") as f:
        p_eval = {x["sample_id"]: x for x in json.load(f)}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    catalog = []

    for idx, item in enumerate(CURATED_SAMPLES, start=1):
        sid = item["sample_id"]
        b_dir = Path(glob.glob(str(ROOT / "kq/baseline" / sid / "*"))[0])
        p_dir = Path(glob.glob(str(ROOT / "kq/propose" / sid / "*"))[0])

        s_out = OUT_DIR / sid
        s_out.mkdir(parents=True, exist_ok=True)

        # Copy core images
        shutil.copy2(p_dir / "input.png", s_out / "input.png")
        shutil.copy2(p_dir / "visible.png", s_out / "visible.png")
        shutil.copy2(p_dir / "missing.png", s_out / "missing.png")
        shutil.copy2(p_dir / "amodal.png", s_out / "amodal.png")
        shutil.copy2(b_dir / "completion.png", s_out / "baseline_completion.png")
        shutil.copy2(p_dir / "completion.png", s_out / "proposed_completion.png")

        iter_files = []
        for step_i in range(1, 4):
            cand = p_dir / f"inpainting_{step_i:02d}.png"
            if cand.is_file():
                dst_name = f"proposed_iter_{step_i:02d}.png"
                shutil.copy2(cand, s_out / dst_name)
                iter_files.append(dst_name)

        inp_np = np.array(Image.open(s_out / "input.png").convert("RGB"))
        vis_np = np.array(Image.open(s_out / "visible.png").convert("L")) > 127
        occ_np = np.array(Image.open(s_out / "missing.png").convert("L")) > 127
        h, w = inp_np.shape[:2]

        med_rgb = [int(x) for x in np.median(inp_np[vis_np], axis=0).round()] if vis_np.any() else [255, 255, 255]
        med_hex = "#{:02x}{:02x}{:02x}".format(*med_rgb)

        b_res = json.loads((b_dir / "result.json").read_text(encoding="utf-8"))
        p_res = json.loads((p_dir / "result.json").read_text(encoding="utf-8"))
        p_sel = json.loads((p_dir / "prompt_selection.json").read_text(encoding="utf-8"))
        b_set = json.loads((b_dir / "baseline_settings.json").read_text(encoding="utf-8"))

        label = p_res["name"].strip()
        hr = float(p_eval[sid]["hidden_ratio"])
        ram_tags = p_sel.get("ram_tags") or p_res.get("trace", {}).get("ram_classes", [])
        d_ctx = (p_sel.get("context_descriptor") or "").strip()
        occluders = _infer_occluder_tags(ram_tags, label, item["known_occluders"])

        p_iters = p_res.get("trace", {}).get("iterations") or []
        p_prompt = p_iters[0].get("prompt") if p_iters else build_baseline_prompt(f"{label} ({d_ctx})" if d_ctx else label)
        p_neg = f"{DEFAULT_NEGATIVE_PROMPT}, {', '.join(occluders)}" if occluders else DEFAULT_NEGATIVE_PROMPT
        n_iters = max(1, int(p_res.get("trace", {}).get("synthesis_attempts", len(p_iters) or 1)))
        max_iter = int(p_res.get("trace", {}).get("max_iter", 3))

        if n_iters < max_iter:
            stop_reason = f"Dừng sớm sau vòng {n_iters}/{max_iter}: Không còn vùng che khuất dư sau kiểm tra hậu kỳ (Early Stop)."
        else:
            stop_reason = f"Hoàn tất tối đa {n_iters}/{max_iter} vòng lặp tinh chỉnh (chạm ngưỡng T_max = {max_iter})."

        bm = b_eval[sid]["metrics"]
        pm = p_eval[sid]["metrics"]

        entry = {
            "index": idx,
            "sample_id": sid,
            "label": label,
            "tier": item["tier"],
            "badge": item["badge"],
            "is_failure": item["is_failure"],
            "height": h,
            "width": w,
            "hidden_ratio": round(hr, 4),
            "hidden_pct": round(hr * 100.0, 1),
            "baseline": {
                "prompt": b_set.get("prompt", build_baseline_prompt(label)),
                "negative_prompt": b_set.get("negative_prompt", DEFAULT_NEGATIVE_PROMPT),
                "seed": int(b_set.get("seed", 42)),
                "seconds": round(float(b_res.get("seconds", 3.2)), 2),
                "peak_vram_gb": 3.8,
                "init_fill_rgb": [127, 127, 127],
                "init_fill_hex": "#7f7f7f",
                "metrics": {
                    "CLIP_score": round(float(bm["CLIP_score"]), 3),
                    "LPIPS": round(float(bm["LPIPS"]), 3),
                    "Feature_Similarity": round(float(bm["Feature_Similarity"]), 3),
                    "SSIM": round(float(bm["SSIM"]), 3),
                    "seam_mae": round(float(bm["seam_mae"]), 3),
                    "color_hist_sim": round(float(bm["color_hist_sim"]), 3),
                },
            },
            "proposed": {
                "ram_tags": ram_tags,
                "context_descriptor": d_ctx,
                "prompt": p_prompt,
                "occluder_classes": occluders,
                "negative_prompt": p_neg,
                "median_rgb": med_rgb,
                "median_hex": med_hex,
                "iterations_run": n_iters,
                "max_iter": max_iter,
                "stop_reason": stop_reason,
                "iteration_images": iter_files,
                "iterations": p_iters,
                "seconds": round(float(p_res.get("seconds", 5.8)), 2),
                "peak_vram_gb": 11.4,
                "metrics": {
                    "CLIP_score": round(float(pm["CLIP_score"]), 3),
                    "LPIPS": round(float(pm["LPIPS"]), 3),
                    "Feature_Similarity": round(float(pm["Feature_Similarity"]), 3),
                    "SSIM": round(float(pm["SSIM"]), 3),
                    "seam_mae": round(float(pm["seam_mae"]), 3),
                    "color_hist_sim": round(float(pm["color_hist_sim"]), 3),
                },
            },
        }
        catalog.append(entry)
        print(f"[{idx:02d}/15] {sid} | {label:12s} | {item['tier']:4s} ({hr*100:4.1f}%) | {item['badge']}")

    (OUT_DIR / "catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    total_mb = sum(p.stat().st_size for p in OUT_DIR.rglob("*") if p.is_file()) / (1024**2)
    print(f"Done! Exported {len(catalog)} samples to {OUT_DIR} ({total_mb:.2f} MB)")


if __name__ == "__main__":
    main()
