"""The licence gate: each rule is shown to fail with a clear message, then the real repository is checked."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

_TOOLS = Path(__file__).resolve().parent.parent / "tools"
_spec = importlib.util.spec_from_file_location("licence_check", _TOOLS / "licence_check.py")
licence_check = importlib.util.module_from_spec(_spec)
sys.modules["licence_check"] = licence_check
_spec.loader.exec_module(licence_check)

HASH = "a" * 64


@pytest.fixture
def policy() -> dict:
    return licence_check.load_policy()


def model(**changes) -> dict:
    entry = {
        "id": "pose-model",
        "description": "A pose model.",
        "licence": "Apache-2.0",
        "licence_url": "https://example.org/LICENSE",
        "files": [{"url": "https://example.org/model.onnx", "sha256": HASH, "path": "model.onnx"}],
    }
    return entry | changes


@pytest.mark.parametrize("licence", ["MIT", "BSD-3-Clause", "Apache-2.0", "MPL-2.0", "LGPL-3.0-or-later", "Zlib"])
def test_permissive_licences_pass(policy, licence):
    assert licence_check.check_package("pkg", licence, policy) is None


@pytest.mark.parametrize("licence", ["AGPL-3.0-only", "GNU Affero General Public License v3"])
def test_agpl_fails(policy, licence):
    assert "is denied" in licence_check.check_package("pkg", licence, policy)


@pytest.mark.parametrize("licence", ["GPL-3.0-only", "GNU General Public License v3 (GPLv3)"])
def test_gpl_only_fails(policy, licence):
    assert "pkg: " in (line := licence_check.check_package("pkg", licence, policy))
    assert "is denied" in line


def test_lgpl_or_gpl_passes_and_gpl_and_mit_fails(policy):
    assert licence_check.check_package("pyside", "LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only", policy) is None
    assert "'GPL-3.0-only' is denied" in licence_check.check_package("pkg", "MIT AND GPL-3.0-only", policy)


def test_parentheses_group_alternatives(policy):
    assert licence_check.check_package("pkg", "(MIT OR GPL-3.0-only) AND BSD-3-Clause", policy) is None


@pytest.mark.parametrize("licence", ["CC-BY-NC-4.0", "Non-commercial use only", "Research only"])
def test_non_commercial_fails(policy, licence):
    assert "is denied" in licence_check.check_package("pkg", licence, policy)


def test_unlisted_licence_fails(policy):
    assert "'Some Custom Terms' is not on the allow list" in licence_check.check_package("pkg", "Some Custom Terms", policy)


def test_no_licence_fails_then_passes_with_exception(policy):
    assert "no licence found" in licence_check.check_package("odd-pkg", None, policy)
    allowed = copy.deepcopy(policy)
    allowed["exceptions"] = {"odd-pkg": {"licence": "Proprietary, redistributable", "reason": "Ships its terms."}}
    assert licence_check.check_package("odd_pkg", None, allowed) is None


def test_exception_cannot_name_a_denied_licence(policy):
    bad = copy.deepcopy(policy)
    bad["exceptions"] = {"odd-pkg": {"licence": "AGPL-3.0", "reason": "x"}}
    assert "exception licence 'AGPL-3.0' is denied" in licence_check.check_package("odd-pkg", None, bad)


@pytest.mark.parametrize("name", ["smpl", "SMPL-X", "smplx", "smplify-x", "mano-torch"])
def test_smpl_family_package_names_fail(policy, name):
    assert "banned SMPL-family word" in licence_check.check_package(name, "MIT", policy)


def test_unrelated_name_containing_the_letters_passes(policy):
    assert licence_check.check_package("romano", "MIT", policy) is None


def test_model_id_smplx_fails(policy):
    lines = licence_check.check_model(model(id="smplx-neutral"), policy)
    assert any("model smplx-neutral" in line and "banned SMPL-family word 'smplx'" in line for line in lines)


def test_model_banned_word_in_description_or_url_fails(policy):
    described = licence_check.check_model(model(description="Body model based on SMPL."), policy)
    assert any("banned SMPL-family word 'smpl'" in line for line in described)
    files = [{"url": "https://example.org/mano/hand.onnx", "sha256": HASH, "path": "hand.onnx"}]
    linked = licence_check.check_model(model(files=files), policy)
    assert any("banned SMPL-family word 'mano'" in line for line in linked)


def test_model_named_romano_passes(policy):
    assert licence_check.check_model(model(id="romano-model"), policy) == []


def test_custom_model_licence_fails_then_passes_when_accepted(policy):
    entry = model(licence="Acme Weights Licence 1.0")
    assert any("'Acme Weights Licence 1.0' is not on the allow list" in line for line in licence_check.check_model(entry, policy))
    accepted = copy.deepcopy(policy)
    accepted["models"] = {"accepted": {"pose-model": {"licence": "Acme Weights Licence 1.0", "reason": "Owner accepted."}}}
    assert licence_check.check_model(entry, accepted) == []
    accepted["models"]["accepted"]["pose-model"]["licence"] = "Acme Weights Licence 2.0"
    assert licence_check.check_model(entry, accepted)


def test_accepted_model_licence_must_still_not_be_denied(policy):
    entry = model(licence="Non-commercial weights")
    accepted = copy.deepcopy(policy)
    accepted["models"] = {"accepted": {"pose-model": {"licence": "Non-commercial weights", "reason": "x"}}}
    assert any("accepted licence 'Non-commercial weights' is denied" in line for line in licence_check.check_model(entry, accepted))


def test_model_needs_https_and_a_hash(policy):
    files = [{"url": "http://example.org/model.onnx", "sha256": "abc", "path": "model.onnx"}]
    lines = licence_check.check_model(model(files=files), policy)
    assert any("is not HTTPS" in line for line in lines)
    assert any("model.onnx has no valid sha256" in line for line in lines)


def test_markers_are_evaluated_for_each_target_not_this_machine():
    windows = licence_check.target_environment("windows-x86_64", "3.11")
    arm = licence_check.target_environment("linux-aarch64", "3.13")
    holds = licence_check.marker_holds
    assert holds(None, windows) and holds("sys_platform == 'win32'", windows) and not holds("sys_platform == 'win32'", arm)
    assert holds("platform_machine == 'aarch64' or platform_machine == 'x86_64'", arm)
    assert not holds("platform_machine == 'aarch64' or platform_machine == 'x86_64'", windows)
    assert holds("python_full_version < '3.12'", windows) and not holds("python_full_version < '3.12'", arm)
    assert not holds("extra == 'dev'", windows)
    assert holds("(sys_platform == 'nowhere' or python_version < '3.100') and os_name != 'x'", arm)
    with pytest.raises(ValueError, match="platform_release"):
        holds("platform_release == '6.1'", arm)


_FIXTURE_LOCK = """
version = 1
requires-python = ">=3.11"

[[package]]
name = "gotha"
version = "0.0.0"
source = { editable = "." }
dependencies = [
    { name = "server-only", marker = "sys_platform == 'linux'" },
    { name = "mystery", marker = "sys_platform == 'win32'" },
]

[package.dev-dependencies]
dev = [{ name = "dev-tool" }]

[[package]]
name = "server-only"
version = "1.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "mystery"
version = "2.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "dev-tool"
version = "3.0"
source = { registry = "https://pypi.org/simple" }
"""


def _fixture_run(tmp_path, monkeypatch, policy_extra: str = ""):
    """The check on a fixture lock and the real policy plus `policy_extra`, run as if on Windows."""
    monkeypatch.setattr(sys, "platform", "win32")
    lock = tmp_path / "uv.lock"
    lock.write_text(_FIXTURE_LOCK, encoding="utf-8")
    policy = tmp_path / "policy.toml"
    policy.write_text(licence_check.POLICY.read_text(encoding="utf-8") + policy_extra, encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"models": [model()]}), encoding="utf-8")
    return licence_check.run(manifest, policy, lock)


def test_a_linux_only_agpl_package_is_caught_on_windows(tmp_path, monkeypatch):
    reviewed = """
[licences.server-only]
licence = "AGPL-3.0-only"
version = "1.0"
url = "https://example.org/server-only/LICENSE"

[licences.mystery]
licence = "MIT"
version = "2.0"
url = "https://example.org/mystery/LICENSE"
"""
    summary, violations = _fixture_run(tmp_path, monkeypatch, reviewed)
    assert violations == ["server-only: 'AGPL-3.0-only' is denied (1.0) [linux-x86_64, linux-aarch64]"]
    assert summary == ["windows-x86_64: 2 packages checked", "linux-x86_64: 2 packages checked",
                       "linux-aarch64: 2 packages checked", "1 models checked"]


def test_a_package_with_no_licence_anywhere_fails(tmp_path, monkeypatch):
    reviewed = '\n[licences.server-only]\nlicence = "MIT"\nversion = "1.0"\nurl = "https://example.org/server-only/LICENSE"\n'
    _, violations = _fixture_run(tmp_path, monkeypatch, reviewed)
    assert violations == ["mystery: not the same on every target and Python, so the policy needs a reviewed [licences] "
                          "entry for it (2.0) [windows-x86_64]"]


def test_a_package_every_target_installs_is_read_from_installed_metadata(policy):
    version = licence_check.metadata.version("pytest")
    assert licence_check.locked_package_problem("pytest", version, True, policy) is None
    assert "run uv sync" in licence_check.locked_package_problem("pytest", "0.0.1", True, policy)
    reviewed = copy.deepcopy(policy)
    reviewed["licences"] = {"pytest": {"licence": "AGPL-3.0-only", "version": version, "url": "https://example.org/"}}
    assert "is denied" in licence_check.locked_package_problem("pytest", version, True, reviewed)


def test_a_reviewed_entry_needs_an_https_url(tmp_path, monkeypatch):
    reviewed = ('\n[licences.server-only]\nlicence = "MIT"\nversion = "1.0"\n\n'
                '[licences.mystery]\nlicence = "MIT"\nversion = "2.0"\nurl = "http://example.org/"\n')
    _, violations = _fixture_run(tmp_path, monkeypatch, reviewed)
    assert violations == ["policy [licences.server-only] needs a licence and an https url",
                          "policy [licences.mystery] needs a licence and an https url"]


def test_an_nvidia_package_without_its_own_exception_fails(policy):
    assert "nvidia-cublas" in policy["exceptions"]
    assert "no licence found" in licence_check.check_package("nvidia-unreviewed", None, policy)


def test_cli_exits_1_for_a_banned_model(tmp_path, capsys):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"models": [model(id="smpl-body")]}), encoding="utf-8")
    assert licence_check.main(["--manifest", str(manifest)]) == 1
    assert "VIOLATION model smpl-body" in capsys.readouterr().out


def test_real_lock_and_manifest_are_clean_for_every_target():
    summary, violations = licence_check.run()
    assert violations == []
    assert [line.split(":")[0] for line in summary[:3]] == ["windows-x86_64", "linux-x86_64", "linux-aarch64"]
    assert summary[3] == "5 models checked"


def test_a_reviewed_licence_holds_only_for_its_version(policy):
    reviewed = copy.deepcopy(policy)
    reviewed["licences"] = {"somepkg": {"licence": "MIT", "version": "1.0", "url": "https://example.org/"}}
    assert licence_check.locked_package_problem("somepkg", "1.0", False, reviewed) is None
    assert licence_check.locked_package_problem("somepkg", "1.1", False, reviewed) == (
        "somepkg: locked at 1.1, but its licence was reviewed for 1.0: "
        "read the licence of the locked version again and update the policy's [licences] entry")
    reviewed["licences"]["somepkg"]["version"] = ["1.0", "1.1"]
    assert licence_check.locked_package_problem("somepkg", "1.1", False, reviewed) is None


def test_a_reviewed_licence_without_a_version_is_a_policy_problem():
    problems = licence_check.policy_problems({"licences": {"somepkg": {"licence": "MIT", "url": "https://example.org/"}}})
    assert problems == ["policy [licences.somepkg] needs the version its licence was read for"]
