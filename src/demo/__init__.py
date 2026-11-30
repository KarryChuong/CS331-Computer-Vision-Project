"""Gradio interactive demo package for Open-World Amodal Appearance Completion."""
from src.demo.gradio_app import (
    DemoRuntime,
    build_demo_app,
    load_demo_catalog,
)

__all__ = [
    "DemoRuntime",
    "build_demo_app",
    "load_demo_catalog",
]
