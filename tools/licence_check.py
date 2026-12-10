"""Licence gate: fails when a dependency or a model breaks the project's licensing decision.

Run with `uv run python tools/licence_check.py`. Exit code 0 when clean, 1 with one line per violation.
It checks the dependency set uv.lock gives each supported target (Windows x86-64, Linux x86-64 and
Linux ARM64), with the same result whichever machine runs it, and makes no network request. A package
that every target installs at the same version is read from its installed metadata (after `uv sync`).
Any other package needs a reviewed [licences] entry or an exception in the policy, or it fails.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from importlib import metadata
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
POLICY = ROOT / "tools" / "licence_policy.toml"
MANIFEST = ROOT / "src" / "gotha" / "models" / "manifest.json"
LOCK = ROOT / "uv.lock"
BANNED_SEGMENTS = {"smpl", "smplx", "smplh", "smplify", "mano"}
_SHA256 = re.compile(r"[0-9a-f]{64}")
_GIT_SHA1 = re.compile(r"[0-9a-f]{40}")  # git blob id of a file, when no SHA-256 is published


def load_policy(path: Path = POLICY) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def banned_segment(text: str) -> str | None:
    """Return the SMPL-family word in `text`, matching whole segments split on non-alphanumerics."""
    for segment in re.split(r"[^a-z0-9]+", text.lower()):
        if segment in BANNED_SEGMENTS:
            return segment
    return None


def _split(expr: str, word: str) -> list[str]:
    """Split on the SPDX operator `word` outside parentheses."""
    parts, depth, start = [], 0, 0
    for match in re.finditer(r"[()]|\s" + word + r"\s", expr):
        if match.group() == "(":
            depth += 1
        elif match.group() == ")":
            depth -= 1
        elif depth == 0:
            parts.append(expr[start:match.start()])
            start = match.end()
    return parts + [expr[start:]]


def _wrapped(expr: str) -> bool:
    if not (expr.startswith("(") and expr.endswith(")")):
        return False
    depth = 0
    for index, char in enumerate(expr):
        depth += (char == "(") - (char == ")")
        if depth == 0:
            return index == len(expr) - 1
    return False


def licence_problem(expr: str, policy: dict) -> str | None:
    """Return why `expr` is not allowed, or None. OR passes if any part is allowed, AND needs every part."""
    expr = expr.strip()
    alternatives = _split(expr, "OR")
    if len(alternatives) > 1:
        problems = [licence_problem(part, policy) for part in alternatives]
        return None if None in problems else "; ".join(problems)
    required = _split(expr, "AND")
    if len(required) > 1:
        problems = [problem for part in required if (problem := licence_problem(part, policy))]
        return "; ".join(problems) or None
    if _wrapped(expr):
        return licence_problem(expr[1:-1], policy)
    if any(re.search(pattern, expr, re.IGNORECASE) for pattern in policy["denied"]):
        return f"'{expr}' is denied"
    if any(re.search(pattern, expr, re.IGNORECASE) for pattern in policy["allowed"]):
        return None
    return f"'{expr}' is not on the allow list"


def check_package(name: str, licence: str | None, policy: dict) -> str | None:
    """Return a violation line for one package, or None."""
    word = banned_segment(name)
    if word:
        return f"{name}: name contains banned SMPL-family word '{word}'"
    exception = policy.get("exceptions", {}).get(normalise(name))
    if exception:
        return f"{name}: exception licence '{exception['licence']}' is denied" if _denied(exception["licence"], policy) else None
    if not licence:
        return f"{name}: no licence found in its installed metadata or in the policy's reviewed [licences]"
    problem = licence_problem(licence, policy)
    return f"{name}: {problem}" if problem else None


def _denied(text: str, policy: dict) -> bool:
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in policy["denied"])


def check_model(entry: dict, policy: dict) -> list[str]:
    """Return violation lines for one manifest entry."""
    model_id = entry.get("id", "<no id>")
    found = []
    texts = [entry.get("id", ""), entry.get("description", ""), entry.get("licence_url", "")]
    texts += [item.get("url", "") for item in entry.get("files", [])]
    for text in texts:
        word = banned_segment(text)
        if word:
            found.append(f"model {model_id}: '{text}' contains banned SMPL-family word '{word}'")
    licence = entry.get("licence")
    accepted = policy.get("models", {}).get("accepted", {}).get(model_id)
    if not licence:
        found.append(f"model {model_id}: no licence")
    elif accepted and accepted["licence"] == licence:
        if _denied(licence, policy):
            found.append(f"model {model_id}: accepted licence '{licence}' is denied")
    elif problem := licence_problem(licence, policy):
        found.append(f"model {model_id}: {problem}")
    if not entry.get("files"):
        found.append(f"model {model_id}: lists no files")
    for item in entry.get("files", []):
        if urlsplit(item.get("url", "")).scheme != "https":
            found.append(f"model {model_id}: url '{item.get('url', '')}' is not HTTPS")
        if not (_SHA256.fullmatch(item.get("sha256") or "") or _GIT_SHA1.fullmatch(item.get("git_sha1") or "")):
            found.append(f"model {model_id}: {item.get('path', '?')} has no valid sha256 or git_sha1")
    return found


def normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def distribution_licence(dist: metadata.Distribution) -> str | None:
    """License-Expression, else a one-line License field, else the License classifiers (all must hold)."""
    expression = dist.metadata.get("License-Expression")
    if expression:
        return expression
    field = (dist.metadata.get("License") or "").strip()
    if field and "\n" not in field and field.upper() != "UNKNOWN":
        return field
    classifiers = [c.split("::")[-1].strip() for c in dist.metadata.get_all("Classifier") or [] if c.startswith("License ::")]
    return " AND ".join(classifiers) or None


_MARKER_TOKEN = re.compile(r"\s*(\(|\)|not\s+in\b|in\b|and\b|or\b|===|==|!=|<=|>=|<|>|'[^']*'|\"[^\"]*\"|[A-Za-z_][A-Za-z0-9_.]*)")

# The platforms the app and its solve server run on (the portability decision), as PEP 508 marker values.
TARGETS = {
    "windows-x86_64": {"os_name": "nt", "sys_platform": "win32", "platform_system": "Windows", "platform_machine": "AMD64"},
    "linux-x86_64": {"os_name": "posix", "sys_platform": "linux", "platform_system": "Linux", "platform_machine": "x86_64"},
    "linux-aarch64": {"os_name": "posix", "sys_platform": "linux", "platform_system": "Linux", "platform_machine": "aarch64"},
}
# Every CPython the project supports (requires-python >= 3.11); a target's set is the union over them.
PYTHONS = ("3.11", "3.12", "3.13", "3.14")


def target_environment(target: str, python: str) -> dict[str, str]:
    return {**TARGETS[target], "python_version": python, "python_full_version": f"{python}.0",
            "implementation_name": "cpython", "platform_python_implementation": "CPython", "extra": ""}


def marker_holds(marker: str | None, env: dict[str, str]) -> bool:
    """Evaluate a PEP 508 environment marker in `env`. A variable `env` lacks raises ValueError."""
    if not marker:
        return True
    tokens = _MARKER_TOKEN.findall(marker)
    position = 0

    def peek() -> str | None:
        return tokens[position] if position < len(tokens) else None

    def take() -> str:
        nonlocal position
        position += 1
        return tokens[position - 1]

    def operand() -> str:
        token = take()
        if token[0] in "'\"":
            return token[1:-1]
        if token not in env:
            raise ValueError(f"marker {marker!r} uses {token}, which the check does not model")
        return env[token]

    def compare(left: str, op: str, right: str) -> bool:
        if op in ("in", "not in"):
            return (left in right) == (op == "in")
        numeric = re.fullmatch(r"\d+(\.\d+)*", left) and re.fullmatch(r"\d+(\.\d+)*", right)
        if numeric:
            left, right = tuple(map(int, left.split("."))), tuple(map(int, right.split(".")))
        return {"==": left == right, "===": left == right, "!=": left != right,
                "<": left < right, "<=": left <= right, ">": left > right, ">=": left >= right}[op]

    def atom() -> bool:
        if peek() == "(":
            take()
            value = expression()
            take()
            return value
        left = operand()
        op = re.sub(r"\s+", " ", take())
        return compare(left, op, operand())

    def conjunction() -> bool:
        value = atom()
        while peek() == "and":
            take()
            value = atom() and value
        return value

    def expression() -> bool:
        value = conjunction()
        while peek() == "or":
            take()
            value = conjunction() or value
        return value

    return expression()


def locked_packages(lock: dict, env: dict[str, str], root: str = "gotha") -> set[tuple[str, str]]:
    """(name, version) of every package in `lock` that installing `root` brings in `env`, with
    requested extras and without development groups. A dependency the lock cannot resolve raises ValueError."""
    by_name: dict[str, list[dict]] = {}
    for package in lock["package"]:
        by_name.setdefault(normalise(package["name"]), []).append(package)
    extras: dict[tuple[str, str], set[str]] = {}
    queue = [{"name": root}]
    while queue:
        dependency = queue.pop()
        if not marker_holds(dependency.get("marker"), env):
            continue
        candidates = [p for p in by_name.get(normalise(dependency["name"]), [])
                      if dependency.get("version") in (None, p["version"])]
        if len(candidates) != 1:
            raise ValueError(f"uv.lock has {len(candidates)} packages matching {dependency}")
        package = candidates[0]
        key = (normalise(package["name"]), package["version"])
        if key not in extras:
            extras[key] = set()
            queue += package.get("dependencies", [])
        for extra in set(dependency.get("extra", [])) - extras[key]:
            extras[key].add(extra)
            queue += package.get("optional-dependencies", {}).get(extra, [])
    return set(extras)


def _installed(name: str, version: str) -> metadata.Distribution | None:
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return None
    return dist if dist.version == version else None


def locked_package_problem(name: str, version: str, everywhere: bool, policy: dict) -> str | None:
    """Check one locked package. One that is not the same version on every target and Python is not
    installed on every checking machine, so it needs a reviewed [licences] entry (or an exception): that
    keeps the result the same whichever machine runs the check. Installed metadata of this exact version
    is checked as well wherever it is present."""
    if normalise(name) in policy.get("exceptions", {}) or banned_segment(name):
        return check_package(name, None, policy)
    dist = _installed(name, version)
    if reviewed := policy.get("licences", {}).get(normalise(name)):
        if version not in _reviewed_versions(reviewed):
            return (f"{name}: locked at {version}, but its licence was reviewed for {' and '.join(_reviewed_versions(reviewed))}: "
                    "read the licence of the locked version again and update the policy's [licences] entry")
        problems = [check_package(name, reviewed["licence"], policy)]
        if dist is not None:
            problems.append(check_package(name, distribution_licence(dist), policy))
        return "; ".join(problem for problem in problems if problem) or None
    if not everywhere:
        return f"{name}: not the same on every target and Python, so the policy needs a reviewed [licences] entry for it"
    if dist is None:
        return f"{name}: {version} is not installed here, so its licence cannot be read: run uv sync"
    return check_package(name, distribution_licence(dist), policy)


def _reviewed_versions(entry: dict) -> list[str]:
    """The version or versions a reviewed licence was read for; empty when the entry names none."""
    versions = entry.get("version", [])
    return [versions] if isinstance(versions, str) else versions


def policy_problems(policy: dict) -> list[str]:
    """Every reviewed licence and exception must name its licence and the https page it was read from,
    and every reviewed licence also the version it was read for."""
    problems = []
    for table in ("licences", "exceptions"):
        for name, entry in policy.get(table, {}).items():
            if not entry.get("licence") or urlsplit(entry.get("url", "")).scheme != "https":
                problems.append(f"policy [{table}.{name}] needs a licence and an https url")
            if table == "licences" and not _reviewed_versions(entry):
                problems.append(f"policy [{table}.{name}] needs the version its licence was read for")
    return problems


def run(manifest: Path = MANIFEST, policy_path: Path = POLICY, lock_path: Path = LOCK) -> tuple[list[str], list[str]]:
    """Run every check, for every target, offline. Returns the summary lines and the violations."""
    policy = load_policy(policy_path)
    lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    violations = policy_problems(policy)
    summary = []
    try:
        sets = {(target, python): locked_packages(lock, target_environment(target, python))
                for target in TARGETS for python in PYTHONS}
    except (ValueError, KeyError) as error:
        return [], violations + [f"uv.lock: the locked dependency sets cannot be read: {error}"]
    everywhere = set.intersection(*sets.values())
    problems: dict[str, list[str]] = {}  # violation -> the targets it holds for
    for target in TARGETS:
        packages = set().union(*(sets[target, python] for python in PYTHONS))
        for name, version in sorted(packages):
            if problem := locked_package_problem(name, version, (name, version) in everywhere, policy):
                problems.setdefault(f"{problem} ({version})", []).append(target)
        summary.append(f"{target}: {len(packages)} packages checked")
    violations += [f"{problem} [{', '.join(targets)}]" for problem, targets in problems.items()]
    for package in lock["package"]:
        word = banned_segment(package["name"])
        if word:
            violations.append(f"uv.lock: package '{package['name']}' contains banned SMPL-family word '{word}'")
    models = json.loads(manifest.read_text(encoding="utf-8"))["models"]
    for entry in models:
        violations += check_model(entry, policy)
    return summary + [f"{len(models)} models checked"], violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check dependency and model licences against the project policy.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST, help="model manifest to check")
    summary, violations = run(parser.parse_args(argv).manifest)
    print("\n".join(summary))
    for line in violations:
        print(f"VIOLATION {line}")
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
