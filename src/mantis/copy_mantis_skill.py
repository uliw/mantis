# Mantis-RTM: A Python library for reaction-transport modeling
#
# Copyright (C), 2026 - Ulrich G. Wortmann
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or (at
# your option) any later version.
#
# This program is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Copy the bundled MANTIS model-setup agent skill into the current working directory."""

from __future__ import annotations

import argparse
import importlib.resources as pkg_resources
import shutil
import sys
from pathlib import Path

SKILL_NAME = "mantis-skills"


def get_skill_source_path() -> Path:
    """Resolve the directory containing the bundled MANTIS agent skill.

    First checks the installed package directory via ``importlib.resources``
    (``mantis/data/skills/mantis-skills``). If not found, falls back to
    searching the repository root under ``.agents/skills/mantis-skills``.

    Returns
    -------
    Path
        Path to the resolved skill directory.

    Raises
    ------
    FileNotFoundError
        If the skill directory cannot be located in any candidate location.
    """
    import mantis

    # 1. Check packaged data directory inside the mantis module
    try:
        pkg_root = pkg_resources.files(mantis)
        candidate = Path(str(pkg_root)) / "data" / "skills" / SKILL_NAME
        if (candidate / "SKILL.md").is_file():
            return candidate
    except Exception:
        pass

    # 2. Check repository root relative to mantis module file
    if hasattr(mantis, "__file__") and mantis.__file__:
        mantis_dir = Path(mantis.__file__).resolve().parent
        for parent in (mantis_dir.parent.parent, mantis_dir.parent):
            candidate = parent / ".agents" / "skills" / SKILL_NAME
            if (candidate / "SKILL.md").is_file():
                return candidate

    raise FileNotFoundError(
        f"Could not locate bundled MANTIS skill '{SKILL_NAME}' in the installed package or repository."
    )


def copy_skill(target_dir: Path | str | None = None, overwrite: bool = False) -> Path:
    """Copy the MANTIS model-setup skill directory into target_dir.

    Parameters
    ----------
    target_dir : Path or str or None, optional
        Destination base directory. Defaults to current working directory (``Path.cwd()``).
        The skill folder ``mantis-skills`` is created inside this directory.
    overwrite : bool, default False
        Whether to overwrite existing files if the destination directory already exists.

    Returns
    -------
    Path
        Destination path of the copied skill directory.
    """
    dest_base = Path(target_dir) if target_dir else Path.cwd()
    dest_dir = dest_base / SKILL_NAME
    source_dir = get_skill_source_path()

    if dest_dir.resolve() == source_dir.resolve():
        print(
            f"Target directory already points to the source skill at: {source_dir}. "
            "No copy needed."
        )
        return dest_dir

    def _ignore_patterns(path: str, names: list[str]) -> set[str]:
        return {
            name
            for name in names
            if name in ("__pycache__", ".pytest_cache")
            or name.endswith((".pyc", ".pyo"))
            or name.startswith(".#")
            or name.startswith("#")
        }

    shutil.copytree(
        source_dir,
        dest_dir,
        dirs_exist_ok=overwrite,
        ignore=_ignore_patterns,
    )
    return dest_dir


def main(argv: list[str] | None = None) -> int:
    """Entry point for the copy_mantis_skill command line tool."""
    parser = argparse.ArgumentParser(
        prog="copy_mantis_skill",
        description="Copy the MANTIS model-setup agent skill into the current working directory.",
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=Path.cwd(),
        help="Destination directory to copy 'mantis-skills' into (default: current working directory).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite files in destination if 'mantis-skills' already exists.",
    )

    args = parser.parse_args(argv)

    try:
        dest_dir = copy_skill(target_dir=args.target_dir, overwrite=args.overwrite)
        print(f"Successfully copied MANTIS skill to: {dest_dir}")
        return 0
    except FileExistsError:
        print(
            f"Error: Target directory '{args.target_dir / SKILL_NAME}' already exists.\n"
            "Use --overwrite to allow writing into the existing directory.",
            file=sys.stderr,
        )
        return 1
    except Exception as exc:
        print(f"Error copying skill: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
