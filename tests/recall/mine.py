"""Mine candidate bug-fix commits for the recall benchmark (RFC 0004 §3).

    python tests/recall/mine.py search            # commit-message search, per rule
    python tests/recall/mine.py filter            # keep commits whose diff adds the fix
    python tests/recall/mine.py search --rule TG002 --pages 2
    python tests/recall/mine.py stats

Stages 1 and 2 of four. Stage 3 is a person confirming each candidate (``triage.py``), and
stage 4 is the evaluator. **This file never runs torch-preflight.** That is the point: a
benchmark assembled from bugs the tool already finds measures nothing. Candidates are selected
by what the *fix* looks like, which is a property of the commit, not of our rules.

Signatures describe the fix, and they are deliberately loose. A loose signature costs a
person a few seconds to reject in triage. A tight one silently drops real cases, and nothing
downstream would ever notice.

Everything is cached under ``~/.cache/torch-preflight-recall`` (override with
``TORCH_PREFLIGHT_RECALL_CACHE``), outside the repository for the same reason the corpus cache
is: config discovery walks up from the scanned file. Both stages resume from the cache, so an
interrupted run costs nothing.

Rate limits
-----------
Search is limited to 30 requests a minute, and GitHub's *secondary* limit is stricter: three
searches in a row tripped it on 2026-12-02. Searches are therefore paced at one every
``SEARCH_PACE`` seconds and back off on a 403. Commit fetches use the core limit (5,000 an
hour) and are paced lightly. A full run is slow on purpose. Do not parallelise it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

CACHE = Path(
    os.environ.get("TORCH_PREFLIGHT_RECALL_CACHE")
    or Path.home() / ".cache" / "torch-preflight-recall"
)
SEARCH_PACE = 8.0
CORE_PACE = 0.3
#: A commit touching this many files is a refactor or a merge-in-disguise. A person cannot
#: tell from its diff which change was the fix.
MAX_FILES = 15


@dataclass(frozen=True)
class Signature:
    """What a fix for one rule's bug class looks like in a diff."""

    queries: Tuple[str, ...]
    #: At least one *added* line must match one of these.
    added: Tuple[str, ...] = ()
    #: ...or at least one *removed* line must match one of these.
    removed: Tuple[str, ...] = ()
    #: If set, the patch as a whole must also mention one of these. Used where the changed
    #: line alone is ambiguous: removing a ``softmax`` is only a TG005 fix next to a
    #: cross-entropy loss.
    context: Tuple[str, ...] = ()
    #: Require more added matches than removed ones. For a guard like ``no_grad`` a fix
    #: *adds* one where there was none; swapping ``no_grad`` for ``inference_mode``, or
    #: re-indenting an existing block, fixes no missing guard. Not used for ``zero_grad``,
    #: where moving the call into the loop is itself the fix.
    net_added: bool = False


SIGNATURES: Dict[str, Signature] = {
    "TG001": Signature(
        queries=(
            "loss.item() memory leak",
            "detach memory leak loss",
            "fix memory leak append loss",
            "total_loss item memory",
        ),
        added=(
            r"(\+=|\.append\().*\.(item|detach)\(\)",
            r"\.(item|detach)\(\).*(\+=|\.append\()",
            r"=\s*\w+\.(item|detach)\(\)",
        ),
    ),
    "TG002": Signature(
        queries=(
            "add torch.no_grad",
            "torch.no_grad evaluation memory",
            "no_grad validation OOM",
            "use inference_mode",
            "wrap eval no_grad",
        ),
        added=(r"\b(no_grad|inference_mode)\(",),
        net_added=True,
    ),
    "TG003": Signature(
        queries=("zero_grad fix", "forgot zero_grad", "missing zero_grad", "add zero_grad"),
        added=(r"\.zero_grad\(",),
    ),
    "TG004": Signature(
        queries=("pin_memory num_workers dataloader", "dataloader num_workers slow"),
        added=(r"\b(pin_memory|num_workers)\s*=",),
    ),
    "TG005": Signature(
        queries=("remove softmax cross entropy", "double softmax", "softmax before CrossEntropyLoss"),
        removed=(r"softmax",),
        context=(r"CrossEntropy|cross_entropy|nll_loss|NLLLoss",),
    ),
    "TG006": Signature(
        queries=("BCEWithLogitsLoss sigmoid fix", "use BCEWithLogitsLoss", "sigmoid BCELoss numerical"),
        added=(r"BCEWithLogitsLoss|binary_cross_entropy_with_logits",),
        removed=(r"BCELoss\(|binary_cross_entropy\(|sigmoid",),
    ),
    "TG008": Signature(
        queries=("set random seed reproducibility", "fix seed numpy torch", "seed everything reproducible"),
        added=(r"manual_seed\(|np\.random\.seed\(|random\.seed\(|seed_everything\(",),
    ),
    "TG011": Signature(
        queries=("forgot model.train()", "model.train() after eval", "switch back to train mode"),
        added=(r"\.train\(\s*(True)?\s*\)",),
    ),
    "TG012": Signature(
        queries=("DistributedSampler fix", "add DistributedSampler", "set_epoch sampler shuffle"),
        added=(r"DistributedSampler|\.set_epoch\(",),
    ),
    "TG014": Signature(
        queries=("gradient accumulation loss scale", "divide loss accumulation steps", "fix grad accumulation"),
        added=(r"/\s*\w*(accum|accumulation|grad_acc)\w*",),
    ),
}

#: Not mined yet, and why, so the gap shows up in ``stats`` rather than being forgotten.
NOT_MINED = {
    "TG007": "a fix removes a sync, and removing `.item()` has too many other reasons",
    "TG010": "projected OOM depends on config and hardware, not one line of code",
    "TG013": "a redundant transfer is rarely fixed in a commit of its own",
}


# ------------------------------------------------------------------------- gh

class RateLimited(Exception):
    """Back off and retry: a rate limit, or a network failure that will pass."""


TRANSIENT = (
    "connection reset", "timeout", "timed out", "eof", "tls handshake",
    "http 500", "http 502", "http 503", "http 504", "no such host",
)


def _gh(endpoint: str, params: Dict[str, str], *, accept: Optional[str] = None) -> dict:
    args = ["gh", "api", "-X", "GET", endpoint]
    for key, value in params.items():
        args += ["-f", f"{key}={value}"]
    if accept:
        args += ["-H", f"Accept: {accept}"]
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode != 0:
        text = (result.stdout + result.stderr).lower()
        if "rate limit" in text:
            raise RateLimited(result.stderr.strip()[:200])
        # A dropped connection or a GitHub 5xx is worth retrying; a 404 or 422 is not.
        if any(t in text for t in TRANSIENT):
            raise RateLimited(f"transient: {result.stderr.strip()[:160]}")
        raise RuntimeError(f"gh api {endpoint} failed: {result.stderr.strip()[:300]}")
    return json.loads(result.stdout)


def _gh_paced(endpoint: str, params: Dict[str, str], pace: float) -> dict:
    delay = 60.0
    for _ in range(6):
        try:
            data = _gh(endpoint, params)
            time.sleep(pace)
            return data
        except RateLimited as exc:
            print(f"    retrying in {delay:.0f}s ({exc})", file=sys.stderr)
            time.sleep(delay)
            delay = min(delay * 2, 900)
    raise RuntimeError(f"still failing after retries: {endpoint}")


def _cached(kind: str, key: str) -> Path:
    digest = hashlib.sha256(key.encode()).hexdigest()[:24]
    path = CACHE / kind / f"{digest}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


# --------------------------------------------------------------------- stage 1

def search(rules: List[str], pages: int) -> None:
    """Commit-message search. Writes ``candidates.jsonl``, one line per unique SHA."""
    out = CACHE / "candidates.jsonl"
    seen: Dict[str, dict] = {}
    if out.exists():
        for line in out.read_text().splitlines():
            row = json.loads(line)
            seen[row["sha"]] = row

    for rule in rules:
        for query in SIGNATURES[rule].queries:
            for page in range(1, pages + 1):
                key = f"{query}|{page}"
                cache = _cached("search", key)
                if cache.exists():
                    data = json.loads(cache.read_text())
                else:
                    print(f"  search {rule} p{page}: {query!r}")
                    data = _gh_paced(
                        "search/commits",
                        {"q": f"{query} merge:false", "per_page": "100", "page": str(page)},
                        SEARCH_PACE,
                    )
                    cache.write_text(json.dumps(data))
                items = data.get("items", [])
                for item in items:
                    sha = item["sha"]
                    # Forks repeat the same commit under many repositories. The SHA is the
                    # identity; the first repository we saw it in is where we fetch it.
                    row = seen.setdefault(
                        sha,
                        {
                            "sha": sha,
                            "repo": item["repository"]["full_name"],
                            "message": item["commit"]["message"][:500],
                            "rules": [],
                            "queries": [],
                        },
                    )
                    if rule not in row["rules"]:
                        row["rules"].append(rule)
                    if query not in row["queries"]:
                        row["queries"].append(query)
                if len(items) < 100:
                    break

    with out.open("w") as fh:
        for row in seen.values():
            fh.write(json.dumps(row) + "\n")
    print(f"{len(seen)} unique candidate commits -> {out}")


# --------------------------------------------------------------------- stage 2

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _hunks(patch: str, side: str) -> List[Tuple[int, int]]:
    """Line ranges a patch changes, inclusive: ``side`` is "parent" or "fix"."""
    groups = (1, 2) if side == "parent" else (3, 4)
    ranges = []
    for line in patch.splitlines():
        match = _HUNK.match(line)
        if match:
            start = int(match.group(groups[0]))
            length = int(match.group(groups[1]) or 1)
            ranges.append((start, start + max(length, 1) - 1))
    return ranges


def _matches(sig: Signature, patch: str) -> bool:
    added = [l[1:] for l in patch.splitlines() if l.startswith("+") and not l.startswith("+++")]
    removed = [l[1:] for l in patch.splitlines() if l.startswith("-") and not l.startswith("---")]
    n_added = sum(1 for l in added if any(re.search(p, l) for p in sig.added))
    if sig.net_added:
        n_removed = sum(1 for l in removed if any(re.search(p, l) for p in sig.added))
        n_added = max(0, n_added - n_removed)
    hit = n_added > 0 or any(re.search(p, l) for p in sig.removed for l in removed)
    if hit and sig.context:
        hit = any(re.search(p, patch) for p in sig.context)
    return hit


def filter_candidates(limit: Optional[int]) -> None:
    """Fetch each candidate's diff and keep files whose patch matches a signature.

    Writes ``hits.jsonl``: one line per (commit, file, rule).
    """
    source = CACHE / "candidates.jsonl"
    if not source.exists():
        sys.exit("no candidates yet: run `mine.py search` first")
    rows = [json.loads(l) for l in source.read_text().splitlines()]
    if limit:
        rows = rows[:limit]

    out = CACHE / "hits.jsonl"
    skipped: Counter = Counter()
    hits = 0
    with out.open("w") as fh:
        for i, row in enumerate(rows, 1):
            cache = _cached("commit", f"{row['repo']}@{row['sha']}")
            if cache.exists():
                commit = json.loads(cache.read_text())
            else:
                if i % 25 == 0:
                    print(f"  fetched {i}/{len(rows)}")
                try:
                    commit = _gh_paced(f"repos/{row['repo']}/commits/{row['sha']}", {}, CORE_PACE)
                except RuntimeError:
                    skipped["fetch failed"] += 1
                    continue
                cache.write_text(json.dumps(commit))

            parents = commit.get("parents") or []
            files = commit.get("files") or []
            if len(parents) != 1:
                skipped["not exactly one parent"] += 1
                continue
            if len(files) > MAX_FILES:
                skipped[f"more than {MAX_FILES} files"] += 1
                continue

            matched = False
            for f in files:
                path, patch = f.get("filename", ""), f.get("patch")
                if not path.endswith(".py") or not patch or f.get("status") == "added":
                    continue
                for rule in row["rules"]:
                    if _matches(SIGNATURES[rule], patch):
                        matched = True
                        hits += 1
                        fh.write(
                            json.dumps(
                                {
                                    "repo": row["repo"],
                                    "fix_sha": row["sha"],
                                    "parent_sha": parents[0]["sha"],
                                    "path": f.get("previous_filename") or path,
                                    "fix_path": path,
                                    "rule": rule,
                                    "hunks": _hunks(patch, "parent"),
                                    "fix_hunks": _hunks(patch, "fix"),
                                    "message": row["message"],
                                    "patch": patch,
                                }
                            )
                            + "\n"
                        )
            if not matched:
                skipped["no signature match"] += 1

    print(f"{hits} (commit, file, rule) hits from {len(rows)} commits -> {out}")
    for reason, n in skipped.most_common():
        print(f"  skipped {n:5d}: {reason}")


# ----------------------------------------------------------------------- stats

def stats() -> None:
    for name in ("candidates.jsonl", "hits.jsonl"):
        path = CACHE / name
        if not path.exists():
            print(f"{name}: not built")
            continue
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        per_rule: Counter = Counter()
        for row in rows:
            for rule in row.get("rules") or [row.get("rule")]:
                per_rule[rule] += 1
        print(f"{name}: {len(rows)}")
        for rule in sorted(set(SIGNATURES) | set(NOT_MINED)):
            if rule in NOT_MINED:
                print(f"  {rule}  not mined: {NOT_MINED[rule]}")
            else:
                print(f"  {rule}  {per_rule.get(rule, 0)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("--rule", action="append", choices=sorted(SIGNATURES))
    s.add_argument("--pages", type=int, default=3, help="pages of 100 per query (max 10)")
    f = sub.add_parser("filter")
    f.add_argument("--limit", type=int)
    sub.add_parser("stats")
    args = parser.parse_args()

    if args.cmd == "search":
        search(args.rule or sorted(SIGNATURES), min(args.pages, 10))
    elif args.cmd == "filter":
        filter_candidates(args.limit)
    else:
        stats()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
