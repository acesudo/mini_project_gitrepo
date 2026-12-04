"""
Tests for Streamlit Cloud entry point and self-contained InceptionResnetV1 fallback.
"""

import ast
from pathlib import Path
import torch

from module4.inception_resnet_v1 import InceptionResnetV1

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_self_contained_inception_resnet_forward_pass():
    """Verify fallback InceptionResnetV1 outputs L2-normalized 512-d embeddings."""
    model = InceptionResnetV1(pretrained=None).eval()
    dummy = torch.randn(1, 3, 160, 160)
    with torch.no_grad():
        out = model(dummy)
    assert out.shape == (1, 512)
    norm = torch.norm(out, p=2, dim=1).item()
    assert abs(norm - 1.0) < 1e-4


def test_streamlit_app_and_packages_valid():
    app_path = ROOT_DIR / "streamlit_app.py"
    pkgs_path = ROOT_DIR / "packages.txt"
    req_path = ROOT_DIR / "requirements.txt"

    assert app_path.is_file()
    assert pkgs_path.is_file()

    # Valid Python syntax
    source = app_path.read_text(encoding="utf-8")
    ast.parse(source)
    assert "AttendanceManager" in source
    assert "FaceMatcher" in source
    assert "camera_input_live" in source
    assert "Roll No" in source
    assert "Section / Dept" in source

    # OpenCV system packages for Streamlit Community Cloud
    pkgs_text = pkgs_path.read_text(encoding="utf-8")
    assert "libgl1" in pkgs_text
    assert "libglib2.0-0" in pkgs_text

    # Requirements includes streamlit & streamlit-camera-input-live without facenet-pytorch pin conflict
    req_lines = [
        line.strip()
        for line in req_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert any(line.startswith("streamlit>=") for line in req_lines)
    assert any(line.startswith("streamlit-camera-input-live") for line in req_lines)
    assert not any(line.startswith("facenet-pytorch") for line in req_lines)
