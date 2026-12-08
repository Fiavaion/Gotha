"""Synthetic solve -> gotha export -> import and check in Unreal Engine 5.8. Needs Unreal, so it
runs only with GOTHA_TEST_UNREAL=1."""

import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest
from mhr_motion import pose_set, walk, write_body

from gotha.cli import main
from gotha.take import Take

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "unreal_verify"


def run(*args):
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)


pytestmark = pytest.mark.skipif(os.environ.get("GOTHA_TEST_UNREAL") != "1", reason="needs Unreal Engine 5.8: set GOTHA_TEST_UNREAL=1")


def test_an_exported_ntsc_take_imports_cleanly_and_matches_its_solve(tmp_path):
    take = Take.create(tmp_path / "synthetic", "synthetic")
    take.frame_rate = Fraction(30000, 1001)
    take.save()
    write_body(take.solve_dir / "body.npz", list(pose_set().values()) + walk())
    assert main(["export", str(take.folder)]) == 0
    expected = tmp_path / "expected.json"
    assert run(TOOLS / "expected.py", take.folder, expected).returncode == 0
    verify = run(TOOLS / "verify.py", take.export_dir / "synthetic.fbx", expected)
    print(verify.stdout)
    assert verify.returncode == 0, verify.stdout + verify.stderr
    assert "imported /Game/Verify/synthetic" in verify.stdout and "PASS" in verify.stdout
