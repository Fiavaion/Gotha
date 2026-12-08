"""Licence gate: fails when a dependency or a model breaks the project's licensing decision.

Run with `uv run python tools/licence_check.py`. Exit code 0 when clean, 1 with one line per violation.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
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
_GIT_SHA1 = re.compile(r"[0-9a-f]{40}")  # git blob id of a file, or of its LFS pointer, when no SHA-256 is published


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
        return f"{name}: no licence found in its metadata"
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
        sha1_pins = (item.get("git_sha1"), item.get("lfs_pointer_sha1"))
        if not (_SHA256.fullmatch(item.get("sha256") or "") or any(_GIT_SHA1.fullmatch(pin or "") for pin in sha1_pins)):
            found.append(f"model {model_id}: {item.get('path', '?')} has no valid sha256, git_sha1 or lfs_pointer_sha1")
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


def marker_holds(marker: str | None) -> bool:
    """Evaluate a PEP 508 environment marker for this machine (extras are never requested)."""
    if not marker:
        return True
    env = {
        "python_version": ".".join(map(str, sys.version_info[:2])),
        "python_full_version": platform.python_version(),
        "os_name": os.name,
        "sys_platform": sys.platform,
        "platform_system": platform.system(),
        "platform_machine": platform.machine(),
        "platform_release": platform.release(),
        "platform_version": platform.version(),
        "platform_python_implementation": platform.python_implementation(),
        "implementation_name": sys.implementation.name,
        "extra": "",
    }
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
        return token[1:-1] if token[0] in "'\"" else env[token]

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


def requirement_name(requirement: str) -> str | None:
    """Name of a requirement whose marker holds here, else None."""
    match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)[^;]*(?:;(.*))?$", requirement)
    return match.group(1) if match and marker_holds(match.group(2)) else None


def dependency_closure(root: str = "gotha") -> tuple[dict[str, metadata.Distribution], list[str]]:
    """Installed distributions reachable from `root`, and the names that are required but not installed."""
    found: dict[str, metadata.Distribution] = {}
    missing: list[str] = []
    queue = [root]
    while queue:
        name = normalise(queue.pop())
        if name in found or name in missing:
            continue
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            missing.append(name)
            continue
        found[name] = dist
        queue += [n for r in dist.requires or [] if (n := requirement_name(r))]
    return found, missing


def run(manifest: Path = MANIFEST, policy_path: Path = POLICY, lock: Path = LOCK) -> tuple[str, list[str]]:
    """Run every check. Returns the summary line and the violations."""
    policy = load_policy(policy_path)
    dists, missing = dependency_closure()
    violations = [f"{name}: required but not installed, so its licence cannot be checked" for name in missing]
    for name, dist in sorted(dists.items()):
        if problem := check_package(name, distribution_licence(dist), policy):
            violations.append(problem)
    for package in tomllib.loads(lock.read_text(encoding="utf-8"))["package"]:
        word = banned_segment(package["name"])
        if word:
            violations.append(f"uv.lock: package '{package['name']}' contains banned SMPL-family word '{word}'")
    models = json.loads(manifest.read_text(encoding="utf-8"))["models"]
    for entry in models:
        violations += check_model(entry, policy)
    return f"{len(dists)} packages, {len(models)} models checked", violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check dependency and model licences against the project policy.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST, help="model manifest to check")
    summary, violations = run(parser.parse_args(argv).manifest)
    print(summary)
    for line in violations:
        print(f"VIOLATION {line}")
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
