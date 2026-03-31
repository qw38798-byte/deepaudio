from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).parent.resolve()
PLATFORM_DEPENDENCY_MARKERS = {
    "triton": "platform_system == 'Linux'",
    "flash-linear-attention": "platform_system == 'Linux'",
    "onnx": "platform_system == 'Linux'",
    "onnxruntime": "platform_system == 'Linux'",
}


def read_requirements() -> list[str]:
    requirements_path = ROOT / "requirements.txt"
    requirements: list[str] = []
    for line in requirements_path.read_text().splitlines():
        requirement = line.strip()
        if not requirement or requirement.startswith("#"):
            continue
        requirements.append(requirement)
    return requirements


def build_requirements() -> tuple[list[str], dict[str, list[str]]]:
    requirements = read_requirements()
    install_requires = []
    for requirement in requirements:
        marker = PLATFORM_DEPENDENCY_MARKERS.get(requirement)
        if marker is not None:
            install_requires.append(f"{requirement}; {marker}")
        else:
            install_requires.append(requirement)
    extras_require: dict[str, list[str]] = {}
    return install_requires, extras_require
install_requires, extras_require = build_requirements()


setup(
    name="deepaudio",
    version="0.1.0",
    description="A modular deep audio research framework built on PyTorch, Lightning, and Hydra",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    include_package_data=True,
    package_data={
        "": ["*.md", "*.txt", "*.yaml", "*.yml", "*.json", "*.ipynb", "*.sh"],
    },
    install_requires=install_requires,
    extras_require=extras_require,
    python_requires=">=3.10",
)
