"""Stage 4 of the recall benchmark: run torch-preflight on confirmed cases (RFC 0004 §3).

    python tests/recall/evaluate.py                 # dev split, with per-case detail
    python tests/recall/evaluate.py --split test    # the reported number; aggregates only

For each confirmed case in ``triage.jsonl`` it fetches the file before and after the fix, at
their pinned SHAs, and analyses each at its original path, so path-based behaviour such as
the test-suite exemption still applies.

- **hit:** the case's rule fires on the parent inside the bug's region. The region is the
  function enclosing a changed hunk, or 5 lines either side of the hunk at module level.
- **test suites:** every table is printed twice, for all cases and excluding files in test
  suites. TG002 exempts test suites by design, so counting those cases as misses alone would
  penalise a deliberate decision. Dropping them silently would look like cherry-picking.
  Reporting both numbers states the choice openly.
- **fix-silenced:** among hits, the rule no longer fires in the corresponding region of the
  fixed file. A hit that keeps firing after the fix means either a partial fix or a rule
  whose idea of the bug is wrong. Both are worth knowing.

The test split
--------------
A case is in ``test`` if the first byte of ``sha256(fix_sha)`` is below 179, about 70%. That
is fixed by the SHA before anyone triages the case, so nobody can choose where a case lands.

``--split dev`` prints every miss, which is what working on a rule needs. ``--split test``
prints aggregates only and appends a line to ``test-runs.log``. That log is committed, so
how often the test number was looked at is part of the record. If a rule changes after a
test run, the next test number is no longer clean, and reports should say so.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).parent
TRIAGE = HERE / "triage.jsonl"
HASHES = HERE / "file_hashes.json"
TEST_LOG = HERE / "test-runs.log"
CACHE = Path(
    os.environ.get("TORCH_PREFLIGHT_RECALL_CACHE")
    or Path.home() / ".cache" / "torch-preflight-recall"
)
MODULE_SLACK = 5
TEST_THRESHOLD = 179


def split_of(fix_sha: str) -> str:
    return "test" if hashlib.sha256(fix_sha.encode()).digest()[0] < TEST_THRESHOLD else "dev"


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


# ------------------------------------------------------------------- fetching

def fetch(repo: str, sha: str, path: str, hashes: Dict[str, str]) -> Optional[str]:
    """The file's text at ``sha``, cached, with its hash checked against the record."""
    target = CACHE / "files" / repo / sha / path
    if not target.exists():
        result = subprocess.run(
            ["gh", "api", f"repos/{repo}/contents/{path}?ref={sha}",
             "-H", "Accept: application/vnd.github.raw"],
            capture_output=True,
        )
        if result.returncode != 0:
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(result.stdout)
    data = target.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    ident = f"{repo}@{sha}:{path}"
    recorded = hashes.setdefault(ident, digest)
    if recorded != digest:
        raise SystemExit(
            f"{ident} changed since it was first fetched ({recorded[:12]} -> {digest[:12]}). "
            "A pinned SHA should never change; investigate before trusting any number."
        )
    return data.decode("utf-8", errors="replace")


# --------------------------------------------------------------------- regions

def region(source: str, hunks: List[List[int]]) -> Optional[List[Tuple[int, int]]]:
    """Line ranges counted as "the bug's location". None if the file does not parse."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    funcs = [
        (n.lineno, n.end_lineno or n.lineno)
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    out = []
    for start, end in hunks:
        enclosing = [f for f in funcs if f[0] <= end and f[1] >= start]
        if enclosing:
            # Innermost: the smallest function overlapping the hunk.
            out.append(min(enclosing, key=lambda f: f[1] - f[0]))
        else:
            out.append((max(1, start - MODULE_SLACK), end + MODULE_SLACK))
    return out


def fires_in(source: str, path: str, rule: str, ranges: List[Tuple[int, int]]) -> bool:
    workdir = CACHE / "work"
    target = workdir / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source)
    try:
        result = subprocess.run(
            ["torch-preflight", "check", str(target), "--format", "json", "--select", rule,
             "--fail-on", "error", "-j", "1"],
            capture_output=True, text=True, cwd=workdir,
        )
        report = json.loads(result.stdout or "{}")
    finally:
        target.unlink()
    return any(
        d["code"] == rule and any(a <= d["line"] <= b for a, b in ranges)
        for d in report.get("diagnostics", [])
    )


# ------------------------------------------------------------------- reporting

def in_test_suite(path: str) -> bool:
    """Is this file part of a test suite?

    Written out here rather than imported from TG002, which exempts test suites by design.
    The evaluator must not borrow the rule's own judgement. The definition matches the rule's
    on purpose, though, so that "excluding test suites" means exactly what the exemption
    covers. If one changes, change both.
    """
    parts = path.replace("\\", "/").split("/")
    if any(part in ("tests", "test", "testing") for part in parts[:-1]):
        return True
    name = parts[-1]
    return name.startswith("test_") or name.endswith(("_test.py", "_tests.py"))


def _report(scope: str, per_rule: Dict[str, Dict[str, int]]) -> Tuple[int, int]:
    total_cases = sum(s["cases"] for s in per_rule.values())
    total_hits = sum(s["hits"] for s in per_rule.values())
    print(f"\n{scope}: {total_cases} cases")
    print(f"{'rule':6} {'cases':>5} {'hits':>5} {'recall':>7}  {'95% CI':>15}  {'fix-silenced':>12}")
    for rule in sorted(per_rule):
        s = per_rule[rule]
        lo, hi = wilson(s["hits"], s["cases"])
        recall = s["hits"] / s["cases"] if s["cases"] else 0.0
        print(f"{rule:6} {s['cases']:5d} {s['hits']:5d} {recall:7.1%}  [{lo:5.1%}, {hi:5.1%}]"
              f"  {s['fix_silenced']:5d}/{s['hits']:<5d}")
    if total_cases:
        lo, hi = wilson(total_hits, total_cases)
        print(f"{'total':6} {total_cases:5d} {total_hits:5d} {total_hits / total_cases:7.1%}"
              f"  [{lo:5.1%}, {hi:5.1%}]")
    excluded = sum(s["unfetchable"] + s["unparseable"] for s in per_rule.values())
    if excluded:
        print(f"({excluded} unfetchable or unparseable, counted as misses)")
    return total_cases, total_hits


# ------------------------------------------------------------------------ main

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    args = parser.parse_args()

    if not TRIAGE.exists():
        sys.exit("no triage.jsonl yet: confirm some cases with triage.py first")
    cases = [
        c for c in (json.loads(l) for l in TRIAGE.read_text().splitlines() if l.strip())
        if c["verdict"] == "confirm" and split_of(c["fix_sha"]) == args.split
    ]
    hashes: Dict[str, str] = json.loads(HASHES.read_text()) if HASHES.exists() else {}

    #: Two tallies: every confirmed case, and those outside test suites.
    tallies: Dict[str, Dict[str, Dict[str, int]]] = {
        scope: defaultdict(lambda: defaultdict(int)) for scope in ("all", "excl. test suites")
    }
    misses: List[str] = []
    for case in cases:
        rule = case["rule"]
        scopes = ["all"] if in_test_suite(case["path"]) else ["all", "excl. test suites"]

        def bump(key: str) -> None:
            for scope in scopes:
                tallies[scope][rule][key] += 1

        bump("cases")
        before = fetch(case["repo"], case["parent_sha"], case["path"], hashes)
        after = fetch(case["repo"], case["fix_sha"], case["fix_path"], hashes)
        where = f"{case['repo']}@{case['fix_sha'][:10]} {case['path']}"
        if before is None or after is None:
            bump("unfetchable")
            misses.append(f"{rule}  unfetchable   {where}")
            continue
        parent_region = region(before, case["hunks"])
        if parent_region is None:
            bump("unparseable")
            misses.append(f"{rule}  unparseable   {where}")
            continue
        if not fires_in(before, case["path"], rule, parent_region):
            misses.append(f"{rule}  miss          {where}")
            continue
        bump("hits")
        fix_region = region(after, case["fix_hunks"]) or []
        if fires_in(after, case["fix_path"], rule, fix_region):
            misses.append(f"{rule}  still fires   {where}")
        else:
            bump("fix_silenced")

    HASHES.write_text(json.dumps(hashes, indent=1, sort_keys=True) + "\n")

    print(f"split: {args.split}")
    totals = {scope: _report(scope, tallies[scope]) for scope in tallies}
    total_cases, total_hits = totals["all"]
    in_scope_cases, in_scope_hits = totals["excl. test suites"]

    if args.split == "dev":
        for line in misses:
            print("  " + line)
    else:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "src/"],
                               capture_output=True, text=True).stdout.strip()
        with TEST_LOG.open("a") as fh:
            fh.write(
                f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}  {head}{'+dirty' if dirty else ''}"
                f"  cases={total_cases} hits={total_hits}"
                f"  excl_test_suites: cases={in_scope_cases} hits={in_scope_hits}\n"
            )
        print(f"(logged to {TEST_LOG.name}; per-case detail is withheld on the test split)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
