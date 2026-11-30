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

# Đặt True nếu muốn nạp đầy đủ trọng số 6 mô-đun để chạy Live GPU Inference trên Colab T4/L4/A100.
# Đặt False nếu chỉ cần bật nhanh giao diện Gradio với bộ Cache 15 mẫu chuẩn trong ~15 giây.
ENABLE_LIVE_GPU_MODELS = True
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
REPO_URL = "https://github.com/tbaouit/CS331.R11-Computer-Vision-Project.git"
PROJECT = Path("/content/cs331") if Path("/content").is_dir() else Path.cwd()

if Path("/content").is_dir():
    if not (PROJECT / ".git").is_dir():
        if PROJECT.exists():
            shutil.rmtree(PROJECT)
        sh("git", "clone", "--branch", "main", REPO_URL, str(PROJECT))
    else:
        sh("git", "-C", str(PROJECT), "pull", "--ff-only", "origin", "main")
    os.chdir(PROJECT)

if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.demo.gradio_app import load_demo_catalog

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
        '''# Ô 3. Cài đặt Gradio & Khởi tạo Single-Load Model Caching (1 lần duy nhất)
# Cài đặt Gradio (>=4.44 hỗ trợ gr.ImageSlider mượt mà)
sh(sys.executable, "-m", "pip", "install", "-q", "gradio>=4.44.0", "scikit-image", "Pillow", "numpy")

DEMO_PYTHON = sys.executable
if ENABLE_LIVE_GPU_MODELS and sys.platform == "linux" and shutil.which("nvidia-smi"):
    # Thiết lập môi trường GPU và tải trọng số nếu chưa có
    if not (PROJECT / "ckpt/sam_vit_h_4b8939.pth").is_file():
        sh(sys.executable, "scripts/setup_colab.py")
    venv_py = PROJECT / ".venv-gpu/bin/python"
    if venv_py.is_file():
        sh(str(venv_py), "-m", "pip", "install", "-q", "gradio>=4.44.0")
        DEMO_PYTHON = str(venv_py)
        site_pkgs = next((PROJECT / ".venv-gpu/lib").glob("python*/site-packages"), None)
        if site_pkgs and str(site_pkgs) not in sys.path:
            sys.path.insert(0, str(site_pkgs))
        for vpath in (
            PROJECT / "vendor/InstaOrder",
            PROJECT / "vendor/Grounded-Segment-Anything",
            PROJECT / "vendor/Grounded-Segment-Anything/GroundingDINO",
            PROJECT / "vendor/recognize-anything",
            PROJECT / "vendor/CLIP",
        ):
            if vpath.is_dir() and str(vpath) not in sys.path:
                sys.path.insert(0, str(vpath))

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
from src.demo.gradio_app import build_demo_app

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
