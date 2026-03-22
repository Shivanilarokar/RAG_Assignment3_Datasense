from __future__ import annotations

from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).resolve().parent


def _read_requirements() -> list[str]:
    requirements_file = ROOT / "requirements.txt"
    if not requirements_file.exists():
        return []

    requirements: list[str] = []
    for line in requirements_file.read_text(encoding="utf-8").splitlines():
        item = line.strip()
        if not item or item.startswith("#"):
            continue
        if item.startswith("-r"):
            continue
        requirements.append(item)
    return requirements


setup(
    name="rag-assignment-3-agentic-rag",
    version="0.1.0",
    description="Agentic RAG with LangGraph, Pinecone, Redis semantic cache, and LangSearch fallback.",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    python_requires=">=3.11,<3.13",
    packages=find_packages(include=["src", "src.*"]),
    include_package_data=True,
    install_requires=_read_requirements(),
)
