from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).parent.resolve()


def read_requirements() -> list[str]:
    requirements_path = ROOT / "requirements.txt"
    requirements: list[str] = []
    for line in requirements_path.read_text().splitlines():
        requirement = line.strip()
        if not requirement or requirement.startswith("#"):
            continue
        requirements.append(requirement)
    return requirements


def build_package_mapping() -> tuple[list[str], dict[str, str]]:
    discovered_packages = find_packages(where=".")
    packages = ["deepaudio"]
    package_dir = {"deepaudio": "."}

    for package_name in discovered_packages:
        packages.append(f"deepaudio.{package_name}")
        package_dir[f"deepaudio.{package_name}"] = package_name.replace(".", "/")

    return packages, package_dir


packages, package_dir = build_package_mapping()


setup(
    name="deepaudio",
    version="0.1.0",
    description="A modular deep audio research framework built on PyTorch, Lightning, and Hydra",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    packages=packages,
    package_dir=package_dir,
    include_package_data=True,
    package_data={
        "": ["*.md", "*.txt", "*.yaml", "*.yml", "*.json", "*.ipynb", "*.sh"],
    },
    install_requires=read_requirements(),
    python_requires=">=3.10",
)
