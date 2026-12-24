"""Unit tests for copy_mantis_skill utility."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from mantis.copy_mantis_skill import (
    SKILL_NAME,
    copy_skill,
    get_skill_source_path,
    main,
)


def test_get_skill_source_path_resolves():
    """Verify get_skill_source_path finds the bundled skill directory."""
    path = get_skill_source_path()
    assert path.is_dir()
    assert (path / "SKILL.md").is_file()
    assert (path / "references").is_dir()


def test_copy_skill_into_target_dir(tmp_path: Path):
    """Verify copying skill creates the mantis-skills tree in target directory."""
    copied_dir = copy_skill(target_dir=tmp_path)
    assert copied_dir == tmp_path / SKILL_NAME
    assert (copied_dir / "SKILL.md").is_file()
    assert (copied_dir / "references" / "configuration.md").is_file()
    assert (copied_dir / "references" / "paper_to_model.md").is_file()
    assert (copied_dir / "references" / "diffusion_and_isotopes.md").is_file()


def test_copy_skill_overwrite_flag(tmp_path: Path):
    """Verify copy_skill handles overwrite properly."""
    copy_skill(target_dir=tmp_path)
    with pytest.raises(FileExistsError):
        copy_skill(target_dir=tmp_path, overwrite=False)

    dest = copy_skill(target_dir=tmp_path, overwrite=True)
    assert dest.is_dir()


def test_main_copies_to_target_dir(tmp_path: Path, capsys):
    """Verify main() CLI copies the skill and reports success."""
    exit_code = main(["--target-dir", str(tmp_path)])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Successfully copied MANTIS skill" in captured.out
    assert (tmp_path / SKILL_NAME / "SKILL.md").is_file()


def test_cli_execution_in_subprocess(tmp_path: Path):
    """Verify the module CLI executes cleanly in a subprocess."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mantis.copy_mantis_skill",
            "--target-dir",
            str(tmp_path),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "Successfully copied MANTIS skill" in result.stdout
    assert (tmp_path / SKILL_NAME / "SKILL.md").is_file()
