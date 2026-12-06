"""Pre-commit safety check: blocks commits that would add files we never want in
the repo. Runs automatically as a git hook (see .githooks/pre-commit), or by hand:

    python scripts/check_commit.py            # check what is staged
    python scripts/check_commit.py --all      # check every tracked + untracked, non-ignored file

Blocks:
  * files larger than MAX_MB
  * forbidden types: PDFs, archives, model checkpoints, virtual-env files
  * files matching .gitignore that were force-added (git add -f)
  * text that looks like a secret (private keys, tokens, passwords)
Exit code 1 = blocked (commit aborted), 0 = OK.
"""
from __future__ import annotations

import re
import hashlib
import json
import subprocess
import sys
from pathlib import Path

MAX_MB = 10.0
FORBIDDEN_SUFFIXES = {".pdf", ".zip", ".7z", ".tar", ".gz", ".tgz", ".pt", ".pth", ".ckpt", ".pkl", ".npz"}
FORBIDDEN_PARTS = {".venv", "__pycache__", ".pytest_cache", "third_party"}
SECRET_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)\b(api[_-]?key|secret|token|password|passwd)\b\s*[:=]\s*['\"][^'\"]{8,}['\"]"),
    re.compile(r"\bghp_[A-Za-z0-9]{30,}\b"),          # GitHub token
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),          # common API-key prefix
]


def git(*args: str) -> list[str]:
    out = subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line.strip()]


def candidate_files(check_all: bool) -> list[str]:
    if check_all:
        return git("ls-files", "--cached", "--others", "--exclude-standard")
    return git("diff", "--cached", "--name-only", "--diff-filter=ACMR")


def published_model(path: Path) -> bool:
    """Allow only explicitly catalogued, checksum-matching published policies."""
    if not path.parts or path.parts[0] != "trained_models" or path.suffix.lower() not in {".zip", ".pkl"}:
        return False
    try:
        catalog = json.loads(Path("trained_models/catalog.json").read_text(encoding="utf-8"))
        record = catalog["files"][path.relative_to("trained_models").as_posix()]
        return (path.stat().st_size == record["bytes"]
                and hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def check(files) -> list[str]:
    """Per-file problems (type, folder, size, secrets) for the given paths."""
    problems: list[str] = []
    for f in files:
        p = Path(f)
        if not p.is_file():
            continue
        if p.suffix.lower() in FORBIDDEN_SUFFIXES and not published_model(p):
            problems.append(f"{f}: forbidden file type ({p.suffix})")
        if FORBIDDEN_PARTS.intersection(p.parts) or any(part.startswith(".venv") for part in p.parts):
            problems.append(f"{f}: inside a folder that must never be committed")
        if p.name == ".env" or p.name.startswith(".env.") or p.suffix.lower() == ".env":
            problems.append(f"{f}: environment file (may hold secrets)")
        size_mb = p.stat().st_size / 1e6
        if size_mb > MAX_MB:
            problems.append(f"{f}: {size_mb:.1f} MB > {MAX_MB} MB limit")
        if p.suffix.lower() in {".py", ".md", ".txt", ".json", ".yaml", ".yml", ".ini", ".cfg", ".toml", ".xml", ".csv"}:
            text = p.read_text(errors="ignore")
            for pat in SECRET_PATTERNS:
                if pat.search(text):
                    problems.append(f"{f}: looks like it contains a secret ({pat.pattern[:30]}...)")
                    break
    return problems


def main() -> int:
    unknown = [a for a in sys.argv[1:] if a != "--all"]
    if unknown:
        print(f"check_commit.py: unknown argument(s) {unknown}; the only option is --all")
        return 2
    check_all = "--all" in sys.argv
    files = candidate_files(check_all)
    problems = check(files)

    # Ignored files that were force-added.
    if files:
        ignored = subprocess.run(["git", "check-ignore", "--no-index", *files],
                                 capture_output=True, text=True).stdout.split()
        problems += [f"{f}: matches .gitignore but is being committed (git add -f?)" for f in ignored]

    scope = "files checked" if check_all else "staged files checked"
    if problems:
        print(f"COMMIT BLOCKED ({len(files)} {scope}):")
        for msg in problems:
            print("  -", msg)
        print("Fix: unstage with  git restore --staged <file>  and update .gitignore if needed.")
        return 1
    print(f"commit check OK ({len(files)} {scope})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
