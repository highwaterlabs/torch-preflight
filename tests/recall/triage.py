"""Stage 3 of the recall benchmark: a person confirms each mined candidate (RFC 0004 §3).

    python tests/recall/triage.py               # review untriaged candidates
    python tests/recall/triage.py --rule TG002  # only one rule's candidates
    python tests/recall/triage.py --summary     # counts so far

For each candidate it shows the commit message and the file's diff, and records a verdict in
``tests/recall/triage.jsonl``, which is committed:

    c         confirm: a real bug of the suggested rule's class, and this diff fixes it
    c TG011   confirm, but as a different rule's class
    o         out of scope: a real training bug that no rule covers (say which in the note)
    r         reject: not a bug fix, or not this class (new code, refactor, swap, ...)
    s         skip for now
    q         quit (everything answered so far is already saved)

What this deliberately does not do
----------------------------------
**It never shows what torch-preflight says about the file.** A labeller who knows the tool
fires is no longer judging the commit. Nor does it show the case's dev/test split, which is
derived from the SHA in ``evaluate.py`` and must not influence the verdict.

The question to ask of each diff: *before this commit, was there a defect of this class, and
does this commit remove it?* Newly written code that happens to include ``no_grad`` is not a
fix, because nothing was defective. Code wrapped in ``no_grad`` that previously ran without
it is.

Only pointers are recorded (repository, SHAs, path, line ranges), never the code itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).parent
TRIAGE = HERE / "triage.jsonl"
CACHE = Path(
    os.environ.get("TORCH_PREFLIGHT_RECALL_CACHE")
    or Path.home() / ".cache" / "torch-preflight-recall"
)
RULE_CODES = {f"TG{n:03d}" for n in range(1, 20)}


def key(row: dict) -> Tuple[str, str, str]:
    return (row["fix_sha"], row["path"], row["rule"])


def load_triage() -> List[dict]:
    if not TRIAGE.exists():
        return []
    return [json.loads(l) for l in TRIAGE.read_text().splitlines() if l.strip()]


def _order(row: dict) -> str:
    # A fixed shuffle. Reviewing in mining order would put every candidate from the first
    # query first, and a labeller's standards drift over a session; spreading queries
    # evenly through the session spreads that drift too.
    return hashlib.sha256(f"order|{row['fix_sha']}|{row['path']}".encode()).hexdigest()


def _labeller() -> str:
    name = subprocess.run(
        ["git", "config", "user.name"], capture_output=True, text=True
    ).stdout.strip()
    return name or os.environ.get("USER", "unknown")


def _show(row: dict, index: int, total: int) -> None:
    color = sys.stdout.isatty()
    green, red, cyan, dim, reset = (
        ("\033[32m", "\033[31m", "\033[36m", "\033[2m", "\033[0m") if color else ("",) * 5
    )
    print("\n" + "=" * 100)
    print(f"[{index}/{total}]  suggested {cyan}{row['rule']}{reset}   {row['repo']}  {row['fix_sha'][:10]}")
    print(f"https://github.com/{row['repo']}/commit/{row['fix_sha']}")
    print(f"file: {row['path']}")
    print(f"{dim}{row['message'].strip()[:600]}{reset}")
    print("-" * 100)
    for line in row["patch"].splitlines():
        if line.startswith("+"):
            print(f"{green}{line}{reset}")
        elif line.startswith("-"):
            print(f"{red}{line}{reset}")
        elif line.startswith("@@"):
            print(f"{cyan}{line}{reset}")
        else:
            print(line)
    print("-" * 100)


def summary() -> None:
    rows = load_triage()
    verdicts = Counter(r["verdict"] for r in rows)
    confirmed = Counter(r["rule"] for r in rows if r["verdict"] == "confirm")
    print(f"{len(rows)} triaged: " + ", ".join(f"{v} {n}" for v, n in verdicts.most_common()))
    for rule, n in sorted(confirmed.items()):
        print(f"  {rule}  {n} confirmed")
    outs = [r.get("note", "") for r in rows if r["verdict"] == "out-of-scope"]
    if outs:
        print("out of scope:")
        for note in outs:
            print(f"  - {note}")


def review(rule_filter: List[str]) -> None:
    source = CACHE / "hits.jsonl"
    if not source.exists():
        sys.exit("no candidates: run `mine.py search` and `mine.py filter` first")
    done = {key(r) for r in load_triage()}
    pending = [
        r
        for r in (json.loads(l) for l in source.read_text().splitlines())
        if key(r) not in done and (not rule_filter or r["rule"] in rule_filter)
    ]
    pending.sort(key=_order)
    if not pending:
        print("nothing left to triage")
        return

    labeller = _labeller()
    print(f"{len(pending)} candidates to review, as {labeller}. Ctrl-D or q to stop.")
    with TRIAGE.open("a") as fh:
        for i, row in enumerate(pending, 1):
            _show(row, i, len(pending))
            while True:
                try:
                    answer = input("verdict [c/c TGxxx/o/r/s/q]: ").strip()
                except EOFError:
                    return
                parts = answer.split()
                if not parts:
                    continue
                cmd = parts[0].lower()
                if cmd == "q":
                    return
                if cmd == "s":
                    break
                if cmd not in ("c", "o", "r"):
                    continue
                rule = row["rule"]
                if cmd == "c" and len(parts) > 1:
                    if parts[1].upper() not in RULE_CODES:
                        print(f"  unknown rule {parts[1]}")
                        continue
                    rule = parts[1].upper()
                try:
                    note = input("note (one line, required for o): ").strip()
                except EOFError:
                    return
                if cmd == "o" and not note:
                    print("  out-of-scope needs a note saying what the bug is")
                    continue
                record: Dict[str, object] = {
                    "repo": row["repo"],
                    "fix_sha": row["fix_sha"],
                    "parent_sha": row["parent_sha"],
                    "path": row["path"],
                    "fix_path": row["fix_path"],
                    "rule": rule,
                    "suggested_rule": row["rule"],
                    "hunks": row["hunks"],
                    "fix_hunks": row["fix_hunks"],
                    "verdict": {"c": "confirm", "o": "out-of-scope", "r": "reject"}[cmd],
                    "note": note,
                    "labeller": labeller,
                    "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                fh.write(json.dumps(record) + "\n")
                fh.flush()
                break


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rule", action="append", default=[])
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        summary()
    else:
        review([r.upper() for r in args.rule])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
