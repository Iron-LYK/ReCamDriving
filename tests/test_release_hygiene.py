from __future__ import annotations

from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_TEXT_LOCATIONS = (
    REPOSITORY_ROOT / "src",
    REPOSITORY_ROOT / "docs",
    REPOSITORY_ROOT / "examples",
    REPOSITORY_ROOT / "integrations",
    REPOSITORY_ROOT / ".gitattributes",
    REPOSITORY_ROOT / ".gitignore",
    REPOSITORY_ROOT / "LICENSE",
    REPOSITORY_ROOT / "README.md",
    REPOSITORY_ROOT / "infer",
    REPOSITORY_ROOT / "environment.yml",
    REPOSITORY_ROOT / "pyproject.toml",
)
BINARY_RELEASE_SUFFIXES = {".avi", ".ckpt", ".mov", ".mp4", ".pt", ".pth", ".safetensors"}
LOCAL_ARTIFACT_DIRECTORIES = {
    Path("checkpoints"),
    Path("outputs"),
    Path("examples/scene_1"),
    Path("examples/scene_2"),
    Path("examples/scene_3"),
    Path("examples/scene_4"),
    Path("examples/gaussianstorm/scene_1"),
    Path("examples/gaussianstorm/scene_2"),
    Path("examples/gaussianstorm/scene_3"),
    Path("examples/gaussianstorm/scene_4"),
    Path("integrations/gaussianstorm/work_dirs"),
}


def _public_text_files() -> list[Path]:
    files: list[Path] = []
    for location in PUBLIC_TEXT_LOCATIONS:
        if location.is_file():
            files.append(location)
        elif location.is_dir():
            files.extend(
                path
                for path in location.rglob("*")
                if path.is_file() and "__pycache__" not in path.parts
            )
    return files


def test_public_text_does_not_contain_internal_absolute_paths() -> None:
    forbidden_fragments = (
        "/" + "data0/",
        "/Users/" + "lyk/",
        "172." + "25.73.13",
    )
    violations: list[str] = []
    for path in _public_text_files():
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for fragment in forbidden_fragments:
            if fragment in content:
                violations.append(f"{path.relative_to(REPOSITORY_ROOT)}: {fragment}")

    assert not violations, "internal paths found:\n" + "\n".join(violations)


def test_repository_does_not_bundle_weights_or_videos() -> None:
    bundled = [
        relative
        for path in REPOSITORY_ROOT.rglob("*")
        for relative in [path.relative_to(REPOSITORY_ROOT)]
        if path.is_file()
        and path.suffix.lower() in BINARY_RELEASE_SUFFIXES
        and not any(
            relative == directory or relative.is_relative_to(directory)
            for directory in LOCAL_ARTIFACT_DIRECTORIES
        )
    ]

    assert not bundled, f"release artifacts must be distributed separately: {bundled}"


def test_required_release_documents_exist() -> None:
    required = [
        "LICENSE",
        "README.md",
        "assets/logo.png",
        "assets/teaser.png",
        "infer",
        "environment.yml",
        "integrations/gaussianstorm/README.md",
        "integrations/gaussianstorm/assembled_frames.example.json",
        "integrations/gaussianstorm/rollouts.example.json",
        "pyproject.toml",
    ]

    missing = [path for path in required if not (REPOSITORY_ROOT / path).is_file()]
    assert not missing, f"missing release documents: {missing}"


def test_examples_do_not_contain_manifests_or_readmes() -> None:
    forbidden = [
        path.relative_to(REPOSITORY_ROOT)
        for path in (REPOSITORY_ROOT / "examples").rglob("*")
        if path.is_file()
        and (path.suffix.lower() in {".yaml", ".yml"} or path.name.lower() == "readme.md")
    ]

    assert not forbidden, f"examples must contain only release assets: {forbidden}"


def test_public_text_does_not_contain_cjk_characters() -> None:
    violations: list[str] = []
    for path in _public_text_files():
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
        for line_number, line in enumerate(lines, start=1):
            characters = sorted(
                {
                    character
                    for character in line
                    if "\u3400" <= character <= "\u4dbf" or "\u4e00" <= character <= "\u9fff"
                }
            )
            if characters:
                violations.append(
                    f"{path.relative_to(REPOSITORY_ROOT)}:{line_number}: " + "".join(characters)
                )

    assert not violations, "CJK text found in public files:\n" + "\n".join(violations)


def test_license_metadata_matches_single_file_distribution() -> None:
    license_text = (REPOSITORY_ROOT / "LICENSE").read_text(encoding="utf-8")
    pyproject_text = (REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8")

    assert "MIT License" in license_text
    assert "Apache License" in license_text
    assert "Version 2.0, January 2004" in license_text
    assert "DiffSynth-Studio" in license_text
    assert 'license = "MIT AND Apache-2.0"' in pyproject_text
    assert 'license-files = ["LICENSE"]' in pyproject_text
