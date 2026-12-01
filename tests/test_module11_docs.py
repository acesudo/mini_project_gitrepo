"""
Module 11 — Technical Documentation Verification Tests.

Verifies that all required architectural documents, Mermaid diagrams,
and college viva preparation guides exist and contain valid diagram fences.
"""

from pathlib import Path
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent / "module11"


@pytest.mark.parametrize(
    "relative_path,expected_mermaid_header",
    [
        ("diagrams/use_case.md", "flowchart LR"),
        ("diagrams/sequence_diagram.md", "sequenceDiagram"),
        ("diagrams/dfd_level_0_and_1.md", "flowchart "),
        ("diagrams/er_diagram.md", "erDiagram"),
        ("diagrams/state_transition.md", "stateDiagram-v2"),
        ("diagrams/technical_workflow.md", "flowchart TD"),
        ("diagrams/system_architecture.md", "flowchart TB"),
    ],
)
def test_mermaid_diagram_files_valid(relative_path, expected_mermaid_header):
    path = BASE_DIR / relative_path
    assert path.is_file(), f"Missing diagram file: {path}"
    content = path.read_text(encoding="utf-8")
    assert "```mermaid" in content
    assert expected_mermaid_header in content
    assert content.count("```mermaid") == content.count("```") // 2 or content.count("```") >= 2


def test_readme_and_viva_guide_present():
    readme = BASE_DIR / "README.md"
    viva = BASE_DIR / "VIVA_QA.md"

    assert readme.is_file()
    assert viva.is_file()

    readme_text = readme.read_text(encoding="utf-8")
    for diagram_file in [
        "diagrams/use_case.md",
        "diagrams/sequence_diagram.md",
        "diagrams/dfd_level_0_and_1.md",
        "diagrams/er_diagram.md",
        "diagrams/state_transition.md",
        "diagrams/technical_workflow.md",
        "diagrams/system_architecture.md",
    ]:
        assert diagram_file in readme_text

    viva_text = viva.read_text(encoding="utf-8")
    assert "FaceNet" in viva_text
    assert "UniqueConstraint" in viva_text
