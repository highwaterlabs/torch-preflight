"""Stage 3 of the recall benchmark: a person confirms each mined candidate (RFC 0004 §3).

    python tests/recall/triage.py                    # review untriaged candidates
    python tests/recall/triage.py --rule TG002       # only one rule's candidates
    python tests/recall/triage.py --summary          # counts so far

    python tests/recall/triage.py --second           # blind second labeller (see below)
    python tests/recall/triage.py --agreement        # Cohen's kappa between the two

For each candidate it shows the commit message and the file's diff, and records a verdict in
``tests/recall/triage.jsonl``, which is committed:

    c         confirm: a real bug of the suggested rule's class, and this diff fixes it
    c TG011   confirm, but as a different rule's class
    o         out of scope: a real training bug that no rule covers (say which in the note)
    r         reject: not a bug fix, or not this class (new code, refactor, swap, ...)
    s         skip for now
    q         quit (everything answered so far is already saved)

Test-suite files are triaged like any other file. Confirm a real fix even when it is in a
test suite: ``evaluate.py`` reports recall both with and without those cases.

What this deliberately does not do
----------------------------------
**It never shows what torch-preflight says about the file.** A labeller who knows the tool
fires is no longer judging the commit. Nor does it show the case's dev/test split, which is
derived from the SHA in ``evaluate.py`` and must not influence the verdict.

**Read ``tests/LABELLING.md`` first.** It defines each rule's bug class and what counts. The
question to ask of each diff: *before this commit, was there a defect of this class, and
does this commit remove it?* Newly written code that happens to include ``no_grad`` is not a
fix, because nothing was defective. Code wrapped in ``no_grad`` that previously ran without
it is.

Only pointers are recorded (repository, SHAs, path, line ranges), never the code itself.

The second labeller
-------------------
``--second`` takes a fixed sample of candidates the first labeller has already judged:
half confirmed, half not, chosen by hashing each candidate's SHA and path rather than by
anyone. It shows them **without the first verdict or note** and writes to
``triage-second.jsonl``. It refuses to run as the first labeller, because agreement with
yourself measures nothing.

The diff comes from the local mining cache if there is one, and otherwise straight from
GitHub, so a second labeller on another machine does not have to re-run the miner. Search
results drift over time, so re-mining would not reproduce the same candidates anyway.

``--agreement`` reports Cohen's kappa over the candidates both labellers judged, three-way
(confirm / reject / out of scope) and as confirm vs. not. It lists the disagreements, which
are where the labelling guidelines need work. Do not resolve a disagreement by overruling
the second labeller.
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
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).parent
TRIAGE = HERE / "triage.jsonl"
SECOND = HERE / "triage-second.jsonl"
CACHE = Path(
    os.environ.get("TORCH_PREFLIGHT_RECALL_CACHE")
    or Path.home() / ".cache" / "torch-preflight-recall"
)
RULE_CODES = {f"TG{n:03d}" for n in range(1, 20)}
GUIDELINES = HERE.parent / "LABELLING.md"


def guidelines_version() -> str:
    """The version line of LABELLING.md, recorded with every verdict. If the guidelines
    change, the labels made under an older version can be found and re-checked."""
    import re

    if GUIDELINES.exists():
        match = re.search(r"\*\*Version (\d+(?:\.\d+)*)", GUIDELINES.read_text())
        if match:
            return match.group(1).strip()
    return "unknown"
VERDICTS = {"c": "confirm", "o": "out-of-scope", "r": "reject"}


def key(row: dict) -> Tuple[str, str, str]:
    """A candidate's identity. Keyed on the rule the miner *suggested*, not the one the
    labeller chose. Otherwise confirming as a different rule (``c TG011``) would make the
    candidate look untriaged, and it would be shown again."""
    return (row["fix_sha"], row["path"], row.get("suggested_rule") or row["rule"])


def _load(path: Path) -> List[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _hash(salt: str, row: dict) -> str:
    return hashlib.sha256(f"{salt}|{row['fix_sha']}|{row['path']}".encode()).hexdigest()


def _labeller() -> str:
    name = subprocess.run(
        ["git", "config", "user.name"], capture_output=True, text=True
    ).stdout.strip()
    return name or os.environ.get("USER", "unknown")


# ------------------------------------------------------------------ candidates

def _mined() -> Dict[Tuple[str, str, str], dict]:
    source = CACHE / "hits.jsonl"
    if not source.exists():
        return {}
    return {key(r): r for r in (json.loads(l) for l in source.read_text().splitlines())}


def _from_github(record: dict) -> Optional[dict]:
    """Rebuild a candidate's message and patch from GitHub, for a second labeller who has
    no mining cache."""
    result = subprocess.run(
        ["gh", "api", f"repos/{record['repo']}/commits/{record['fix_sha']}"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        return None
    commit = json.loads(result.stdout)
    for f in commit.get("files") or []:
        if record["fix_path"] in (f.get("filename"), f.get("previous_filename")):
            return {
                **{k: record[k] for k in ("repo", "fix_sha", "parent_sha", "path", "fix_path",
                                          "hunks", "fix_hunks")},
                "rule": record.get("suggested_rule") or record["rule"],
                "message": commit["commit"]["message"][:500],
                "patch": f.get("patch") or "",
            }
    return None


# --------------------------------------------------------------------- display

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


# ---------------------------------------------------------------------- review

def _review(rows: List[dict], out: Path) -> None:
    """Show each candidate and append a verdict to ``out``."""
    labeller = _labeller()
    version = guidelines_version()
    print(f"{len(rows)} candidates to review, as {labeller}, under guidelines {version}.")
    print("Read tests/LABELLING.md first. Ctrl-D or q to stop.")
    with out.open("a") as fh:
        for i, row in enumerate(rows, 1):
            _show(row, i, len(rows))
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
                if cmd not in VERDICTS:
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
                    "verdict": VERDICTS[cmd],
                    "note": note,
                    "labeller": labeller,
                    "guidelines": version,
                    "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                fh.write(json.dumps(record) + "\n")
                fh.flush()
                break


def review_first(rule_filter: List[str]) -> None:
    mined = _mined()
    if not mined:
        sys.exit("no candidates: run `mine.py search` and `mine.py filter` first")
    done = {key(r) for r in _load(TRIAGE)}
    pending = [
        r for k, r in mined.items()
        if k not in done and (not rule_filter or r["rule"] in rule_filter)
    ]
    # A fixed shuffle. Reviewing in mining order would put every candidate from the first
    # query first, and a labeller's standards drift over a session; spreading queries
    # evenly through the session spreads that drift too.
    pending.sort(key=lambda r: _hash("order", r))
    if not pending:
        print("nothing left to triage")
        return
    _review(pending, TRIAGE)


def second_sample(first: List[dict], size: int) -> List[dict]:
    """Half confirmed, half not, each half in hash order. Nobody picks the sample."""
    confirmed = sorted((r for r in first if r["verdict"] == "confirm"), key=lambda r: _hash("second", r))
    others = sorted((r for r in first if r["verdict"] != "confirm"), key=lambda r: _hash("second", r))
    half = size // 2
    take_c = min(len(confirmed), half)
    take_o = min(len(others), size - take_c)
    take_c = min(len(confirmed), size - take_o)
    return confirmed[:take_c] + others[:take_o]


def review_second(size: int) -> None:
    first = _load(TRIAGE)
    if not first:
        sys.exit("the first labeller has not triaged anything yet")
    me = _labeller()
    if any(r["labeller"] == me for r in first):
        sys.exit(f"{me} is a first labeller; the second labeller must be someone else")

    done = {key(r) for r in _load(SECOND)}
    sample = [r for r in second_sample(first, size) if key(r) not in done]
    mined = _mined()
    rows = []
    for record in sample:
        row = mined.get(key(record)) or _from_github(record)
        if row is None:
            print(f"  could not load {record['repo']}@{record['fix_sha'][:10]}; skipping")
            continue
        rows.append(row)
    # Shown in a fresh hash order so the confirmed half does not come first.
    rows.sort(key=lambda r: _hash("second-order", r))
    if not rows:
        print("nothing left to review")
        return
    _review(rows, SECOND)


# ------------------------------------------------------------------- agreement

def cohen_kappa(pairs: List[Tuple[str, str]]) -> float:
    n = len(pairs)
    if n == 0:
        return float("nan")
    observed = sum(a == b for a, b in pairs) / n
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(left[c] * right[c] for c in set(left) | set(right)) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def agreement() -> None:
    first = {key(r): r for r in _load(TRIAGE)}
    second = {key(r): r for r in _load(SECOND)}
    both = [k for k in second if k in first]
    if not both:
        print("no candidates judged by both labellers yet")
        return

    def label(r: dict) -> str:
        # A confirm under a different rule is a different verdict.
        return f"confirm {r['rule']}" if r["verdict"] == "confirm" else r["verdict"]

    three = [(label(first[k]), label(second[k])) for k in both]
    binary = [(first[k]["verdict"] == "confirm", second[k]["verdict"] == "confirm") for k in both]
    print(f"{len(both)} candidates judged by both")
    print(f"  kappa, full verdict:       {cohen_kappa(three):.2f}")
    print(f"  kappa, confirm vs. not:    {cohen_kappa([(str(a), str(b)) for a, b in binary]):.2f}")
    print(f"  raw agreement:             {sum(a == b for a, b in three) / len(three):.0%}")
    disagreements = [k for k in both if label(first[k]) != label(second[k])]
    if disagreements:
        print("disagreements, which are where the guidelines need work:")
        for k in disagreements:
            a, b = first[k], second[k]
            print(f"  {a['repo']}@{a['fix_sha'][:10]} {a['path']}")
            print(f"    first:  {label(a):22} {a.get('note', '')}")
            print(f"    second: {label(b):22} {b.get('note', '')}")


def summary() -> None:
    rows = _load(TRIAGE)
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
    second = _load(SECOND)
    if second:
        print(f"second labeller: {len(second)} judged")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rule", action="append", default=[])
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--second", action="store_true", help="blind second-labeller pass")
    parser.add_argument("--sample", type=int, default=50, help="second-labeller sample size")
    parser.add_argument("--agreement", action="store_true")
    args = parser.parse_args()
    if args.summary:
        summary()
    elif args.agreement:
        agreement()
    elif args.second:
        review_second(args.sample)
    else:
        review_first([r.upper() for r in args.rule])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
