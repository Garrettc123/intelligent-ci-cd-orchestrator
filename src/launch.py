"""Garcar independent CI: fetch approved PR branches and execute real tests.

No GitHub Actions, secrets, synthetic test outcomes, merges or deployments.
Disposable source checkout per cycle; only evidence reports survive.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from cicd_orchestrator import load_manifest, run, verify


class TransientFetchError(RuntimeError):
    """Retryable transport failure; never includes raw credential-bearing stderr."""


def _clone(repo: dict, workspace: Path, *, timeout: int = 120) -> None:
    owner_repo = repo["github_repository"]
    branch = repo["branch"]
    target = workspace / repo["directory"]
    if target.exists() or target.is_symlink():
        raise RuntimeError(f"Refusing to overwrite existing checkout: {target}")
    if not all(isinstance(x, str) and x for x in (owner_repo, branch)):
        raise ValueError("Invalid GitHub source or branch")
    url = f"https://github.com/{owner_repo}.git"
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", "/tmp"),
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GCM_INTERACTIVE": "Never",
        "LANG": "C.UTF-8",
    }
    # Public repositories need no secret. A private checkout requires a
    # separately scoped read-only GitHub token, used ONLY by this clone child.
    # It must never appear in the URL, argv, report or test process environment.
    with tempfile.TemporaryDirectory(prefix="garcar-ci-auth-", dir=workspace) as auth_dir:
        if repo.get("private", False):
            token = os.environ.get("GARCAR_CI_GITHUB_READ_TOKEN", "")
            if len(token) < 20 or "\n" in token or "\r" in token:
                raise RuntimeError("Private repository read-only Git credential is not configured")
            askpass = Path(auth_dir) / "askpass"
            askpass.write_text(
                '#!/bin/sh\n'
                'case "$1" in\n'
                '  *Username*) printf "%s\n" "x-access-token" ;;\n'
                '  *Password*) printf "%s\n" "$GARCAR_CI_GITHUB_READ_TOKEN" ;;\n'
                '  *) exit 1 ;;\n'
                'esac\n',
                encoding="utf-8",
            )
            askpass.chmod(0o700)
            env["GIT_ASKPASS"] = str(askpass)
            env["GIT_ASKPASS_REQUIRE"] = "force"
            env["GARCAR_CI_GITHUB_READ_TOKEN"] = token
        result = subprocess.run(
            ["git", "-c", "credential.helper=", "clone",
             *([] if repo.get("full_history") is True else ["--depth", "1"]),
             "--single-branch", "--branch", branch, "--", url, str(target)],
            env=env, cwd=workspace, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, timeout=timeout, check=False,
        )
    if result.returncode:
        message = (result.stderr or "").lower()
        transient = (
            "could not resolve host", "connection timed out", "connection reset",
            "failed to connect", "early eof", "remote end hung up unexpectedly",
            "returned error: 502", "returned error: 503", "returned error: 504",
        )
        error_type = TransientFetchError if any(x in message for x in transient) else RuntimeError
        raise error_type(
            f"Git clone failed for {owner_repo}/{branch}: exit {result.returncode}"
        )


def _clone_with_retry(repo: dict, workspace: Path) -> None:
    """At most three attempts; failed partial clones never enter the test workspace."""
    target = workspace / repo["directory"]
    if target.exists() or target.is_symlink():
        raise RuntimeError("Refusing to overwrite existing checkout")
    for attempt in range(3):
        try:
            with tempfile.TemporaryDirectory(prefix="fetch-", dir=workspace) as scratch:
                staging = Path(scratch)
                _clone(repo, staging)
                source = staging / repo["directory"]
                if source.is_symlink() or not source.is_dir():
                    raise RuntimeError("Clone did not produce a checkout directory")
                source.rename(target)
            return
        except (TransientFetchError, subprocess.TimeoutExpired):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)




# Historical reports on a 512MB Railway evidence volume are bounded to avoid
# exhausting the storage and preventing subsequent CI runs. Reports are not
# externally immutable; preserve important reports separately before rotation.
_EVIDENCE_FOLDER = re.compile(r"^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{8}$")


def rotate_evidence(output: Path, keep: int = 12) -> int:
    """Keep newest N *verified* report folders; never follow symlinks.

    Invalid or corrupt evidence is deliberately NOT removed automatically:
    operators must inspect it, rather than silently erasing failure records.
    """
    if keep < 1:
        raise ValueError("Evidence retention must keep at least one report")
    if output.is_symlink():
        raise ValueError("Evidence output must not be a symlink")
    candidates: list[Path] = []
    for path in output.iterdir():
        if path.is_symlink() or not path.is_dir() or not _EVIDENCE_FOLDER.fullmatch(path.name):
            continue
        if verify(path):
            candidates.append(path)
    candidates.sort(key=lambda p: p.name, reverse=True)
    removed = 0
    for path in candidates[keep:]:
        shutil.rmtree(path)
        removed += 1
    return removed


def launch_once(manifest: Path, output: Path, profile: str = "smoke") -> tuple[dict, Path]:
    """Freshly clone approved public branches, then check true command results."""
    repos, _ = load_manifest(manifest, profile)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="garcar-ci-checkouts-") as temporary:
        workspace = Path(temporary)
        clone_errors: dict[str, str] = {}
        for repo in repos:
            try:
                _clone_with_retry(repo, workspace)
            except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                clone_errors[repo["directory"]] = f"{type(exc).__name__}: {exc}"
                # The missing checkout will be BLOCKED by the core runner.
        report, location = run(manifest, workspace, output, profile)
    if clone_errors:
        report["source_fetch_errors"] = clone_errors
        data = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
        (location / "report.json").write_bytes(data)
        (location / "report.sha256").write_text(
            hashlib.sha256(data).hexdigest() + "  report.json\n"
        )
    if not verify(location):
        raise RuntimeError("CI evidence integrity verification failed")
    # The active report is verified before any old, also-verified reports rotate.
    rotate_evidence(output, keep=12)
    return report, location


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Garcar CI: real smoke checks on approved public GitHub branches"
    )
    parser.add_argument("--manifest", type=Path, default=Path("config/garcar-checks.json"))
    parser.add_argument("--output", type=Path, default=Path("ci-results"))
    parser.add_argument("--profile", choices=("smoke", "full"), default="smoke")
    parser.add_argument(
        "--interval", type=int, default=0, help="Seconds between fresh runs; 0 = once"
    )
    args = parser.parse_args(argv)
    if args.interval and args.interval < 300:
        parser.error("Continuous interval must be at least 300 seconds")
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, stop)
    while not stopping:
        try:
            report, location = launch_once(args.manifest, args.output, args.profile)
            event = {
                "runner": "garcar-independent-ci",
                "status": report["status"],
                "report_directory": str(location),
                "evidence_verified": True,
                "deployment_performed": False,
                "source_fetch_failures": {
                    name: detail.split(":", 1)[0]
                    for name, detail in report.get("source_fetch_errors", {}).items()
                },
                "repositories": [
                    {
                        "name": record["repository"],
                        "status": record["status"],
                        "commit": record.get("commit"),
                        "checks": [
                            {
                                "name": check["name"], "status": check["status"],
                                "exit_code": check["exit_code"],
                            }
                            for check in record["checks"]
                        ],
                    }
                    for record in report["repositories"]
                ],
            }
            print(json.dumps(event, sort_keys=True), flush=True)
            exit_code = 0 if report["status"] == "passed" else 1
        except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            print(json.dumps({
                "runner": "garcar-independent-ci",
                "status": "failed_or_blocked",
                "error": f"{type(exc).__name__}: {exc}",
                "deployment_performed": False,
            }), flush=True)
            exit_code = 1
        if not args.interval:
            return exit_code
        next_at = time.monotonic() + args.interval
        while not stopping and time.monotonic() < next_at:
            time.sleep(min(1, max(.05, next_at - time.monotonic())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
