"""Generate the standalone Colab notebook `notebooks/Amodal_Demo_Gradio_Colab.ipynb` for live Gradio Demo."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MARKDOWN_INTRO = """# CS331.R11 — Demo Hệ Thống Trực Tiếp (Gradio Blocks • Monochrome)
## **Open-World Amodal Appearance Completion — Baseline (SD2 Direct) vs. Proposed**

- **Cho phép chọn toàn bộ ảnh trong Dataset COCO-A (`820+` mẫu) + `30` mẫu tiêu biểu đóng gói sẵn**:
  - Tự động phát hiện và giải nén `cocoa.zip` từ Google Drive (`/content/drive/MyDrive/CS331/cocoa.zip` hoặc `amodal_project/cocoa.zip`) hoặc thư mục `cocoa/` cục bộ để mở khóa **toàn bộ `820+` ảnh trong dataset** (kèm ô tìm kiếm nhanh theo tên vật thể / split / ID và phân trang lưới ảnh `30 ảnh/trang`).
  - Ngay cả khi không gắn Google Drive, hệ thống vẫn luôn có sẵn **30 mẫu tiêu biểu** đi kèm mã nguồn GitHub.
- **Mặc định chạy trực tiếp từ đầu trên GPU (`ENABLE_LIVE_GPU_MODELS = True`)**:
  - Tách riêng hoàn toàn 2 chặng thực thi: **Chặng 1 chạy riêng Pipeline Baseline** (`RGB(127)` → `Prompt tĩnh` → `SD2 Direct 1 lượt`), **Chặng 2 chạy riêng Pipeline Đề xuất** (`Module 1: RAM++ & CLIP` → `Module 2: GDINO + SAM` → `Module 3: InstaOrder` → `Module 4: SD2 Lặp & Alpha Blending 5 px`).
- **Dự phòng an toàn khi rớt mạng / lỗi GPU**:
  - Có nút phụ **`⚡ Xem kết quả chạy sẵn (Dự phòng)`** và cơ chế `Auto-Fallback` tự động đọc từ `demo_assets/` hoặc `kq/` / `runs/` trên Google Drive.
"""

CELLS = [
    (
        "markdown",
        MARKDOWN_INTRO,
    ),
    (
        "code",
        '''# Ô 1. Kiểm tra phần cứng GPU & gắn Google Drive (để nạp toàn bộ 820+ ảnh từ cocoa.zip nếu có)
import os, sys, subprocess, shutil, json
from pathlib import Path

# Mặc định True: Nạp đầy đủ trọng số mô hình để CHẠY TRỰC TIẾP TỪ ĐẦU trên GPU cho mọi mẫu được chọn.
ENABLE_LIVE_GPU_MODELS = True
# Mặc định True trên Colab để tự động tìm cocoa.zip & runs/ trên Google Drive (nếu bỏ qua vẫn dùng được 30 mẫu GitHub).
MOUNT_GOOGLE_DRIVE = True

os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTHONUNBUFFERED"] = "1"

def sh(*cmd):
    print(">", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True)

if shutil.which("nvidia-smi"):
    sh("nvidia-smi")
else:
    print("[Notice] Không phát hiện GPU CUDA -> Khi chạy trên giao diện, hệ thống sẽ tự động dùng chế độ Dự phòng.")

if MOUNT_GOOGLE_DRIVE and Path("/content").is_dir() and not Path("/content/drive/MyDrive").is_dir():
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception as exc:
        print("[Notice] Không gắn Google Drive (sẽ dùng 30 mẫu tích hợp sẵn trong GitHub):", exc)
''',
    ),
    (
        "code",
        '''# Ô 2. Đồng bộ mã nguồn & nạp toàn bộ Dataset COCO-A (820+ mẫu từ cocoa.zip / cocoa/ + 30 mẫu tiêu biểu)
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

for _k in list(sys.modules):
    if _k == "src" or _k.startswith(("src.", "ram", "groundingdino", "GroundingDINO")):
        sys.modules.pop(_k, None)

from src.demo.gradio_app import _ensure_clean_runtime_and_orjson, discover_cocoa_dataset_root, load_full_dataset_catalog

_ensure_clean_runtime_and_orjson()
cocoa_dir = discover_cocoa_dataset_root()
catalog = load_full_dataset_catalog(cocoa_root=cocoa_dir)
curated_n = sum(1 for x in catalog if x.get("is_curated"))
print(f"Tổng số mẫu sẵn sàng chọn trên giao diện: {len(catalog)} mẫu ({curated_n} mẫu tiêu biểu + {len(catalog) - curated_n} mẫu Dataset mở rộng)")
if cocoa_dir is not None:
    print(f"Nguồn Dataset đầy đủ: {cocoa_dir}\\n")
else:
    print("[Tip] Đặt tệp cocoa.zip tại /content/drive/MyDrive/CS331/cocoa.zip (hoặc amodal_project/cocoa.zip) để mở khóa toàn bộ 820+ ảnh.\\n")

print(f"{'#':<5} {'Sample ID':<28} {'Lớp (c)':<14} {'Che khuất':<14} {'Ghi chú'}")
print("-" * 96)
for item in catalog[:15]:
    occ_str = f"{item['hidden_pct']:.1f}% ({item['tier']})"
    print(f"{item['index']:03d}   {item['sample_id']:<28} {item['label']:<14} {occ_str:<14} {item['badge']}")
if len(catalog) > 15:
    print(f"... và {len(catalog) - 15} mẫu khác trong Dataset (có thể tìm kiếm & phân trang trực tiếp trên Gradio).")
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
        sh(sys.executable, "-m", "pip", "install", "-q", "gradio>=4.44.0", "Pillow", "numpy", "pycocotools")
except Exception as exc:
    print(f"[Fallback Warning] Lỗi mạng khi cài gói phụ thuộc ({exc}) -> Thử cài gói tối thiểu cho Gradio...")
    try:
        sh(sys.executable, "-m", "pip", "install", "-q", "gradio>=4.44.0", "Pillow", "numpy")
    except Exception as inner_exc:
        print(f"[Notice] Giữ nguyên các gói sẵn có trong môi trường ({inner_exc}).")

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
        print(f"[Ready] Đã nạp xong toàn bộ mô hình GPU! Sẵn sàng CHẠY TRỰC TIẾP TỪ ĐẦU cho cả {len(RUNTIME.catalog)} mẫu.")
    except Exception as exc:
        print(f"[Fallback Warning] Không thể nạp trước toàn bộ mô hình GPU ({type(exc).__name__}: {exc}).")
        print("[Ready] Bạn vẫn có thể mở Ô 5 để chạy thử hoặc dùng nút « Xem kết quả chạy sẵn (Dự phòng) ».")
else:
    print(f"[Ready] DemoRuntime sẵn sàng ({len(RUNTIME.catalog)} mẫu; hỗ trợ chế độ Dự phòng khi không có GPU).")
''',
    ),
    (
        "code",
        '''# Ô 4. Kiểm tra nhanh tính toàn vẹn của danh mục Dataset trước khi mở giao diện
inp_check = RUNTIME.load_sample_inputs(RUNTIME.catalog[0])
last_check = RUNTIME.load_sample_inputs(RUNTIME.catalog[-1])
print(f"Tổng số mẫu sẵn sàng chọn : {len(RUNTIME.catalog)} mẫu ({RUNTIME.curated_count} mẫu tiêu biểu + {len(RUNTIME.catalog) - RUNTIME.curated_count} mẫu Dataset)")
print(f"Thiết bị thực thi hiện tại: {RUNTIME.device.upper()}")
print(f"Mẫu đầu (#001)            : {RUNTIME.catalog[0]['sample_id']} ({RUNTIME.catalog[0]['label']}) — shape={inp_check['input_rgb'].shape}")
print(f"Mẫu cuối (#{len(RUNTIME.catalog):03d})           : {RUNTIME.catalog[-1]['sample_id']} ({RUNTIME.catalog[-1]['label']}) — shape={last_check['input_rgb'].shape}")
print("-> Chạy tiếp Ô 5 để mở giao diện Đen Trắng Hiện Đại và bấm « ▶ CHẠY TRỰC TIẾP TỪ ĐẦU (GPU) ».")
''',
    ),
    (
        "code",
        '''# Ô 5. Khởi chạy Giao diện Gradio Blocks (Toàn bộ Dataset COCO-A • Mặc định chạy trực tiếp từ đầu)
for _k in list(sys.modules):
    if _k.startswith("src.demo"):
        sys.modules.pop(_k, None)
from src.demo.gradio_app import _ensure_clean_runtime_and_orjson, DemoRuntime, build_demo_app

_ensure_clean_runtime_and_orjson()
if "RUNTIME" not in globals() or RUNTIME is None:
    RUNTIME = DemoRuntime()
demo = build_demo_app(RUNTIME)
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
