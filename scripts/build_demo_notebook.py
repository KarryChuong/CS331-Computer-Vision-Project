"""Generate the standalone Colab notebook `notebooks/Amodal_Demo_Gradio_Colab.ipynb` for live Gradio Demo."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MARKDOWN_INTRO = """# 🎓 CS331.R11 — Demo Hệ Thống Trực Tiếp (Gradio Blocks)
## **Open-World Amodal Appearance Completion — Baseline (SD2 Direct) vs. Proposed**

Notebook độc lập phục vụ **Demo trực tiếp khi bảo vệ đồ án (Slide 19)** và **Hỏi đáp Hội đồng (Q&A)**:
- **Kho 15 mẫu COCO-A tuyển chọn (`demo_assets/cocoa_demo_15/`)**: Đầy đủ 3 mức che khuất **Nhẹ (`< 20%`)**, **Trung bình (`20%–50%`)**, **Nặng (`> 50%`)**, bao gồm **3 mẫu định tính ở Slide 17** (`dog bed`, `plate`, `Sofa`) và **2 ca phân tích lỗi ở Slide 18** (`Plate (donut)`, `bathtub`).
- **2 Chế độ vận hành linh hoạt**:
  1. **Dùng Cache chuẩn (`< 0.5s`)**: Tải tức thì kết quả thực nghiệm đã kiểm chứng từ `kq/` kèm luồng log 5 bước, 6 độ đo và giải thích cơ chế — giúp duyệt nhanh nhiều mẫu khi trả lời câu hỏi hội đồng.
  2. **Chạy trực tiếp trên GPU (`Live GPU Inference`)**: Khởi tạo **Single-Load Caching** (`FoundationModels`: `RAM++`, `CLIP`, `GroundingDINO`, `SAM ViT-H`, `InstaOrder`, `SD2 Inpainting` + `CLIP/DINO/LPIPS` đánh giá), giải phóng VRAM giữa các chặng (`torch.cuda.empty_cache()`), đo `torch.cuda.max_memory_allocated()` thực tế và cập nhật `gr.Progress` 5 bước theo thời gian thực.
- **Khóa hàng đợi an toàn**: `demo.queue(max_size=5)` chống tràn VRAM khi bấm chạy liên tiếp.
"""

CELLS = [
    (
        "markdown",
        MARKDOWN_INTRO,
    ),
    (
        "code",
        '''# Ô 1. Kiểm tra phần cứng GPU & cấu hình chế độ Demo
import os, sys, subprocess, shutil, json
from pathlib import Path

# Đặt False (mặc định): Khởi chạy cực nhanh trong ~15 giây với kho Cache chuẩn 30 mẫu COCO-A từ kq/.
# Đặt True nếu muốn nạp thêm toàn bộ trọng số GPU để chạy Live Inference trực tiếp trên Colab.
ENABLE_LIVE_GPU_MODELS = False
MOUNT_GOOGLE_DRIVE = False  # Tùy chọn: Đặt True nếu muốn gắn Google Drive.

os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTHONUNBUFFERED"] = "1"

def sh(*cmd):
    print(">", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True)

if shutil.which("nvidia-smi"):
    sh("nvidia-smi")
else:
    print("[Notice] Không phát hiện GPU CUDA -> Hệ thống sẽ chạy ở chế độ Cache chuẩn (<0.5s/mẫu).")

if MOUNT_GOOGLE_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception as exc:
        print("[Notice] Bỏ qua mount Drive:", exc)
''',
    ),
    (
        "code",
        '''# Ô 2. Đồng bộ mã nguồn & kiểm tra kho 15 mẫu COCO-A tuyển chọn
import importlib

REPO_URL = "https://github.com/tbaouit/CS331.R11-Computer-Vision-Project.git"
PROJECT = Path("/content/cs331") if Path("/content").is_dir() else Path.cwd()

if Path("/content").is_dir():
    if not (PROJECT / ".git").is_dir():
        if PROJECT.exists():
            shutil.rmtree(PROJECT)
        sh("git", "clone", "--branch", "main", REPO_URL, str(PROJECT))
    else:
        sh("git", "-C", str(PROJECT), "fetch", "origin", "main")
        sh("git", "-C", str(PROJECT), "reset", "--hard", "origin/main")
    os.chdir(PROJECT)

if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

# Xóa toàn bộ cache module cũ trong RAM để đảm bảo nạp đúng phiên bản mới nhất trên đĩa
for _k in list(sys.modules):
    if _k == "src" or _k.startswith(("src.", "ram", "groundingdino", "GroundingDINO")):
        sys.modules.pop(_k, None)

from src.demo.gradio_app import _ensure_clean_runtime_and_orjson, load_demo_catalog

_ensure_clean_runtime_and_orjson()
catalog = load_demo_catalog()
print(f"Đã nạp thành công {len(catalog)} mẫu COCO-A chuẩn từ: {PROJECT / 'demo_assets/cocoa_demo_15'}\\n")
print(f"{'#':<4} {'Sample ID':<28} {'Lớp (c)':<14} {'Che khuất':<14} {'Ghi chú'}")
print("-" * 95)
for item in catalog:
    occ_str = f"{item['hidden_pct']:.1f}% ({item['tier']})"
    print(f"{item['index']:02d}   {item['sample_id']:<28} {item['label']:<14} {occ_str:<14} {item['badge']}")
''',
    ),
    (
        "code",
        '''# Ô 3. Cài đặt Gradio & Khởi tạo Single-Load Model Caching (Trực tiếp trên Python Colab, không trộn .venv-gpu)
import importlib
from src.demo.gradio_app import _ensure_clean_runtime_and_orjson

# 1. Gỡ bỏ triệt để mọi đường dẫn .venv-gpu/site-packages khỏi sys.path và đảm bảo orjson hoạt động 100%
_ensure_clean_runtime_and_orjson()

# 2. Cài đặt Gradio (chỉ cài thêm thư viện nặng khi ENABLE_LIVE_GPU_MODELS = True)
if ENABLE_LIVE_GPU_MODELS:
    sh(
        sys.executable, "-m", "pip", "install", "-q",
        "transformers==4.48.3", "diffusers==0.37.1",
        "gradio>=4.44.0", "scikit-image", "Pillow", "numpy",
        "lpips", "open_clip_torch", "segment-anything", "supervision==0.25.1",
        "fairscale", "addict", "yapf", "easydict", "ftfy", "gdown", "omegaconf", "pycocotools", "timm"
    )
else:
    sh(sys.executable, "-m", "pip", "install", "-q", "gradio>=4.44.0", "Pillow", "numpy")
# Xóa cache transformers/diffusers cũ (5.x) trong RAM nếu Colab đã import sẵn trước đó
for _k in list(sys.modules):
    if _k == "src" or _k.startswith(("src.", "transformers", "diffusers", "ram", "groundingdino", "GroundingDINO")):
        sys.modules.pop(_k, None)
_ensure_clean_runtime_and_orjson()

if ENABLE_LIVE_GPU_MODELS and sys.platform == "linux" and shutil.which("nvidia-smi"):
    # Clone vendor repos (thuần Python) nếu chưa có
    (PROJECT / "vendor").mkdir(exist_ok=True)
    for v_name, v_url in (
        ("Grounded-Segment-Anything", "https://github.com/IDEA-Research/Grounded-Segment-Anything.git"),
        ("recognize-anything", "https://github.com/xinyu1205/recognize-anything.git"),
        ("InstaOrder", "https://github.com/POSTECH-CVLab/InstaOrder.git"),
        ("CLIP", "https://github.com/openai/CLIP.git"),
    ):
        v_dir = PROJECT / "vendor" / v_name
        if not (v_dir / ".git").exists():
            sh("git", "clone", "--depth", "1", v_url, str(v_dir))
    for vpath in (
        PROJECT / "vendor/InstaOrder",
        PROJECT / "vendor/Grounded-Segment-Anything",
        PROJECT / "vendor/Grounded-Segment-Anything/GroundingDINO",
        PROJECT / "vendor/recognize-anything",
        PROJECT / "vendor/CLIP",
    ):
        if vpath.is_dir() and str(vpath) not in sys.path:
            sys.path.insert(0, str(vpath))
    # Tải checkpoint vào ckpt/ nếu chưa có (tái sử dụng ngay nếu đã tải trước đó)
    if not (PROJECT / "ckpt/sam_vit_h_4b8939.pth").is_file():
        sh(sys.executable, "scripts/download_weights.py")

for _k in list(sys.modules):
    if _k == "src" or _k.startswith(("src.", "ram", "groundingdino", "GroundingDINO")):
        sys.modules.pop(_k, None)
from src.demo.gradio_app import DemoRuntime

RUNTIME = DemoRuntime()
if ENABLE_LIVE_GPU_MODELS and RUNTIME.device == "cuda":
    RUNTIME.preload_for_live_gpu(warm_metrics=True)
else:
    print("[Ready] DemoRuntime sẵn sàng ở chế độ Cache tức thì (15 mẫu COCO-A từ kq/).")
''',
    ),
    (
        "code",
        '''# Ô 4. Kiểm tra nhanh luồng 5 bước (Sanity Check) trước khi mở giao diện
from src.demo.gradio_app import format_sample_choice

first_choice = format_sample_choice(RUNTIME.catalog[0])
stream_steps = list(RUNTIME.run_comparison_stream(first_choice, seed=42, live_gpu=False))
b_img, p_img, slider_pair, metrics_html, explain_html, summary_txt, iter_imgs, final_log = stream_steps[-1]

print("=== TÓM TẮT TỰ ĐỘNG ===")
print(summary_txt)
print("\\n=== NHẬT KÝ THỰC THI (LIVE LOG) ===")
print(final_log)
''',
    ),
    (
        "code",
        '''# Ô 5. Khởi chạy Giao diện Gradio Blocks (Public Share Link + Inline Preview)
for _k in list(sys.modules):
    if _k.startswith("src.demo"):
        sys.modules.pop(_k, None)
from src.demo.gradio_app import _ensure_clean_runtime_and_orjson, DemoRuntime, build_demo_app

_ensure_clean_runtime_and_orjson()
if "RUNTIME" not in globals() or RUNTIME is None:
    RUNTIME = DemoRuntime()
demo = build_demo_app(RUNTIME)
# queue(max_size=5) đã được kích hoạt để khóa hàng đợi, tránh lỗi tràn VRAM khi bấm liên tiếp.
demo.launch(
    share=True,
    inline=True,
    show_error=True,
)
''',
    ),
]


def main() -> None:
    nb_cells = []
    for idx, (kind, src) in enumerate(CELLS, start=1):
        if kind == "code":
            compile(src, f"demo_cell_{idx}", "exec")
            nb_cells.append(
                {
                    "cell_type": "code",
                    "id": f"gradio-demo-{idx:02d}",
                    "metadata": {},
                    "source": src.splitlines(keepends=True),
                    "outputs": [],
                    "execution_count": None,
                }
            )
        else:
            nb_cells.append(
                {
                    "cell_type": "markdown",
                    "id": f"gradio-demo-{idx:02d}",
                    "metadata": {},
                    "source": src.splitlines(keepends=True),
                }
            )

    notebook = {
        "cells": nb_cells,
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "name": "Amodal_Demo_Gradio_Colab.ipynb",
                "provenance": [],
                "gpuType": "T4",
            },
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
        },
    }
    target = ROOT / "notebooks" / "Amodal_Demo_Gradio_Colab.ipynb"
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {target} ({len(nb_cells)} cells)")


if __name__ == "__main__":
    main()
