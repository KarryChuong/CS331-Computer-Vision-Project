"""Generate the standalone Colab notebook `notebooks/Amodal_Demo_Gradio_Colab.ipynb` for live Gradio Demo."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MARKDOWN_INTRO = """# CS331.R11 — Demo Hệ Thống Trực Tiếp (Gradio Blocks • Monochrome)
## **Open-World Amodal Appearance Completion — Baseline (SD2 Direct) vs. Proposed**

- **30 mẫu COCO-A chuẩn bị sẵn (`demo_assets/cocoa_demo_15/`)**: Chia đều 3 mức che khuất **Nhẹ (`< 20%`, 10 mẫu)**, **Trung bình (`20%–50%`, 10 mẫu)**, **Nặng (`> 50%`, 10 mẫu)**, bao gồm các mẫu định tính và phân tích lỗi trên slide bảo vệ.
- **Mặc định chạy trực tiếp từ đầu trên GPU (`ENABLE_LIVE_GPU_MODELS = True`)**:
  - Khi chọn mẫu, giao diện chỉ nạp **3 ảnh Đầu vào + Thông tin mẫu**.
  - Bấm **`▶ CHẠY TRỰC TIẾP TỪ ĐẦU (GPU)`** để thực thi trực tiếp toàn bộ 5 chặng mô hình (`SD2 Direct` → `RAM++ & CLIP` → `GroundingDINO + SAM + InstaOrder` → `SD2 Inpainting & Seam Blending` → `6 Độ đo`).
- **Dự phòng an toàn khi rớt mạng / lỗi GPU**:
  - Có nút phụ **`⚡ Xem kết quả chạy sẵn (Dự phòng khi mất mạng / lỗi GPU)`** và cơ chế `Auto-Fallback` tự động chuyển sang kết quả lưu sẵn nếu quá trình suy luận gặp sự cố mạng hoặc thiếu VRAM.
"""

CELLS = [
    (
        "markdown",
        MARKDOWN_INTRO,
    ),
    (
        "code",
        '''# Ô 1. Kiểm tra phần cứng GPU & cấu hình chế độ chạy trực tiếp từ đầu (Mặc định)
import os, sys, subprocess, shutil, json
from pathlib import Path

# Mặc định True: Nạp đầy đủ trọng số mô hình để CHẠY TRỰC TIẾP TỪ ĐẦU trên GPU cho mọi mẫu được chọn.
# Chỉ đặt False nếu mất mạng hoàn toàn và chỉ muốn mở nhanh chế độ dự phòng.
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
    print("[Notice] Không phát hiện GPU CUDA -> Khi chạy trên giao diện, hệ thống sẽ tự động dùng chế độ Dự phòng.")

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
        '''# Ô 2. Đồng bộ mã nguồn & kiểm tra danh mục 30 mẫu COCO-A chuẩn bị sẵn
import importlib

REPO_URL = "https://github.com/tbaouit/CS331.R11-Computer-Vision-Project.git"
PROJECT = Path("/content/cs331") if Path("/content").is_dir() else Path.cwd()

if Path("/content").is_dir():
    try:
        if not (PROJECT / ".git").is_dir():
            if PROJECT.exists():
                shutil.rmtree(PROJECT)
            sh("git", "clone", "--branch", "main", REPO_URL, str(PROJECT))
        else:
            sh("git", "-C", str(PROJECT), "fetch", "origin", "main")
            sh("git", "-C", str(PROJECT), "reset", "--hard", "origin/main")
    except Exception as exc:
        print(f"[Fallback Warning] Không kết nối được GitHub ({exc}) -> Tiếp tục dùng mã nguồn hiện có tại {PROJECT}.")
    if PROJECT.is_dir():
        os.chdir(PROJECT)

if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

# Xóa cache module cũ trong RAM để đảm bảo nạp đúng phiên bản mới nhất trên đĩa
for _k in list(sys.modules):
    if _k == "src" or _k.startswith(("src.", "ram", "groundingdino", "GroundingDINO")):
        sys.modules.pop(_k, None)

from src.demo.gradio_app import _ensure_clean_runtime_and_orjson, load_demo_catalog

_ensure_clean_runtime_and_orjson()
catalog = load_demo_catalog()
print(f"Đã chuẩn bị sẵn {len(catalog)} mẫu COCO-A tại: {PROJECT / 'demo_assets/cocoa_demo_15'}\\n")
print(f"{'#':<4} {'Sample ID':<28} {'Lớp (c)':<14} {'Che khuất':<14} {'Ghi chú'}")
print("-" * 95)
for item in catalog:
    occ_str = f"{item['hidden_pct']:.1f}% ({item['tier']})"
    print(f"{item['index']:02d}   {item['sample_id']:<28} {item['label']:<14} {occ_str:<14} {item['badge']}")
''',
    ),
    (
        "code",
        '''# Ô 3. Cài đặt thư viện & nạp sẵn các mô hình GPU để chạy trực tiếp từ đầu (Có chịu lỗi khi rớt mạng)
import importlib
from src.demo.gradio_app import _ensure_clean_runtime_and_orjson

# 1. Làm sạch sys.path (không trộn .venv-gpu) và đảm bảo orjson hoạt động 100%
_ensure_clean_runtime_and_orjson()

# 2. Cài đặt thư viện cho chế độ chạy trực tiếp GPU (hoặc cài tối thiểu nếu mất mạng)
try:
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
except Exception as exc:
    print(f"[Fallback Warning] Lỗi mạng khi cài gói phụ thuộc ({exc}) -> Thử cài gói tối thiểu cho Gradio...")
    try:
        sh(sys.executable, "-m", "pip", "install", "-q", "gradio>=4.44.0", "Pillow", "numpy")
    except Exception as inner_exc:
        print(f"[Notice] Giữ nguyên các gói sẵn có trong môi trường ({inner_exc}).")

# Xóa cache transformers/diffusers cũ (5.x) trong RAM nếu Colab đã import sẵn trước đó
for _k in list(sys.modules):
    if _k == "src" or _k.startswith(("src.", "transformers", "diffusers", "ram", "groundingdino", "GroundingDINO")):
        sys.modules.pop(_k, None)
_ensure_clean_runtime_and_orjson()

# 3. Tải mã nguồn mô hình nền tảng & trọng số GPU
if ENABLE_LIVE_GPU_MODELS and sys.platform == "linux" and shutil.which("nvidia-smi"):
    try:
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
        if not (PROJECT / "ckpt/sam_vit_h_4b8939.pth").is_file():
            sh(sys.executable, "scripts/download_weights.py")
    except Exception as exc:
        print(f"[Fallback Warning] Không tải đủ trọng số GPU do lỗi mạng ({exc}). Giao diện vẫn mở bình thường với chế độ Dự phòng.")

for _k in list(sys.modules):
    if _k == "src" or _k.startswith(("src.", "ram", "groundingdino", "GroundingDINO")):
        sys.modules.pop(_k, None)
from src.demo.gradio_app import DemoRuntime

RUNTIME = DemoRuntime()
if ENABLE_LIVE_GPU_MODELS and RUNTIME.device == "cuda":
    try:
        RUNTIME.preload_for_live_gpu(warm_metrics=True)
        print("[Ready] Đã nạp xong toàn bộ mô hình GPU! Sẵn sàng CHẠY TRỰC TIẾP TỪ ĐẦU cho cả 30 mẫu.")
    except Exception as exc:
        print(f"[Fallback Warning] Không thể nạp trước toàn bộ mô hình GPU ({type(exc).__name__}: {exc}).")
        print("[Ready] Bạn vẫn có thể mở Ô 5 để chạy thử hoặc dùng nút « Xem kết quả chạy sẵn (Dự phòng) ».")
else:
    print(f"[Ready] DemoRuntime sẵn sàng ({len(RUNTIME.catalog)} mẫu chuẩn bị sẵn; hỗ trợ chế độ Dự phòng khi không có GPU).")
''',
    ),
    (
        "code",
        '''# Ô 4. Kiểm tra tính toàn vẹn của 30 mẫu đầu vào & dữ liệu dự phòng trước khi mở giao diện
inp_check = RUNTIME.load_sample_inputs(RUNTIME.catalog[0])
print(f"Tổng số mẫu chuẩn bị sẵn : {len(RUNTIME.catalog)} mẫu (10 Nhẹ + 10 TB + 10 Nặng)")
print(f"Thiết bị thực thi hiện tại: {RUNTIME.device.upper()}")
print(f"Mẫu mặc định #01          : {RUNTIME.catalog[0]['sample_id']} ({RUNTIME.catalog[0]['label']}) — shape={inp_check['input_rgb'].shape}")
print("-> Chạy tiếp Ô 5 để mở giao diện Đen Trắng Hiện Đại và bấm « ▶ CHẠY TRỰC TIẾP TỪ ĐẦU (GPU) ».")
''',
    ),
    (
        "code",
        '''# Ô 5. Khởi chạy Giao diện Gradio Blocks (Theme Đen Trắng Hiện Đại • Mặc định chạy trực tiếp từ đầu)
for _k in list(sys.modules):
    if _k.startswith("src.demo"):
        sys.modules.pop(_k, None)
from src.demo.gradio_app import _ensure_clean_runtime_and_orjson, DemoRuntime, build_demo_app

_ensure_clean_runtime_and_orjson()
if "RUNTIME" not in globals() or RUNTIME is None:
    RUNTIME = DemoRuntime()
demo = build_demo_app(RUNTIME)
# queue(max_size=5) khóa hàng đợi an toàn khi chạy trực tiếp trên GPU.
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
