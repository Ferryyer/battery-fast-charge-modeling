"""Verify the installed wheel and its source distribution without importing local code."""

import json
import subprocess
import sys
import tarfile
import tempfile
from importlib.metadata import distribution
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def check_artifacts() -> None:
    package = distribution("battery-fast-charge-modeling")
    plugin = Path(".claude-plugin/plugin.json")
    skill = Path("skills/battery-fast-charge-modeling/SKILL.md")
    license_file = Path("LICENSE")
    assert (
        package.version
        == json.loads((ROOT / plugin).read_text(encoding="utf-8"))["version"]
    )
    assert package.metadata["License-Expression"] == "PolyForm-Noncommercial-1.0.0"
    assert package.metadata.get_all("License-File") == ["LICENSE"]
    installed = [
        p for p in package.files or () if p.as_posix().endswith("/licenses/LICENSE")
    ]
    assert len(installed) == 1
    assert installed[0].read_binary() == (ROOT / license_file).read_bytes()

    modules = list(ROOT.glob("battery_modeling/*.py"))
    for path in modules:
        copy = Path(package.locate_file(path.relative_to(ROOT)))
        assert copy.resolve() != path.resolve(), "Expected an installed wheel"
        assert copy.read_bytes() == path.read_bytes(), path.name

    (archive,) = (ROOT / "dist").glob("*.tar.gz")
    prefix = f"battery_fast_charge_modeling-{package.version}"
    with tarfile.open(archive) as source:
        for item in source.getmembers():
            assert item.uid == item.gid == 0 and not item.uname and not item.gname, (
                item.name
            )
        expected = [
            ROOT / path
            for path in (plugin, skill, license_file, "README.md", "pyproject.toml")
        ]
        for path in expected + modules + list(ROOT.glob("tests/test_*.py")):
            member = f"{prefix}/{path.relative_to(ROOT).as_posix()}"
            with source.extractfile(member) as file:
                assert file.read() == path.read_bytes(), member


def check_commands() -> None:
    with tempfile.TemporaryDirectory() as directory:

        def run(*args: str) -> str:
            return subprocess.check_output(
                args, cwd=directory, text=True, encoding="utf-8"
            )

        for command in (
            ("battery-model",),
            ("battery-audit",),
            (sys.executable, "-I", "-m", "battery_modeling.additional_figures"),
        ):
            help_text = run(*command, "--help")
            assert all(opt in help_text for opt in ("--threshold", "--q3-window", "--q3-validation"))
        report = json.loads(run("battery-model", "--demo", "--check-input"))
        assert report["data_source"] == "synthetic_demo"
        assert (report["n_train"], report["n_test"], report["skipped_cycle_rows"]) == (
            40,
            9,
            0,
        )
        preview = json.loads(run("battery-model", "--demo", "--q3-window", "75", "--check-input"))
        assert preview.pop("q3") == {
            "window": 75,
            "n_test_ready": 9,
            "n_test_insufficient": 0,
            "n_validation_cells": 40,
            "n_validation_points": 5000,
        }
        assert preview == report
        common = json.loads(run("battery-model", "--demo", "--q3-validation", "common", "--check-input"))
        sample = common.pop("q3")
        assert common == report
        assert (sample["validation_start"], sample["validation_end"]) == (151, 200)
        assert [r["window"] for r in sample["windows"]] == [50, 100, 125, 150]
        assert {r["n_validation_points"] for r in sample["windows"]} == {2000}
        assert not list(Path(directory).iterdir())


if __name__ == "__main__":
    check_artifacts()
    check_commands()
