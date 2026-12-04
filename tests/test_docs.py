"""Tests that docs/rules.md and README.md stay in sync with the RULES registry."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from torch_preflight.diagnostics import Category, Severity
from torch_preflight.rules import RULES

REPO_ROOT = Path(__file__).resolve().parents[1]
RULES_DOC = REPO_ROOT / "docs" / "rules.md"
README_DOC = REPO_ROOT / "README.md"

# Rule codes deliberately omitted from RULES and documented as such in docs/rules.md.
EXEMPT_CODES = frozenset({"TG009"})

_RULE_CODE_RE = re.compile(r"\bTG\d{3}\b")
_README_RULE_COUNT_RE = re.compile(r"\*\*(\d+) rules for bugs\b")


def _read_doc_or_skip(path: Path) -> str:
    if not path.is_file():
        pytest.skip(f"{path.name} not present at {path} (e.g. installed-wheel test run)")
    return path.read_text(encoding="utf-8")


def _parse_rules_table(markdown: str) -> list[tuple[str, str, str]]:
    """Return ``(code, severity_cell, category_cell)`` rows from the rules table."""
    lines = markdown.splitlines()
    rows: list[tuple[str, str, str]] = []
    in_table = False

    for line in lines:
        stripped = line.strip()
        if not in_table:
            if stripped.startswith("|") and "Code" in stripped and "Severity" in stripped and "Category" in stripped:
                in_table = True
            continue

        if not stripped.startswith("|"):
            break

        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) < 3:
            continue
        # Skip the markdown separator row (`|---|---|...|`).
        if all(set(cell) <= {"-", ":", " "} for cell in cells):
            continue

        code = cells[0].strip("*` ")
        rows.append((code, cells[1], cells[2]))

    return rows


def test_rules_table_matches_registry() -> None:
    text = _read_doc_or_skip(RULES_DOC)
    rows = _parse_rules_table(text)
    assert rows, "Could not parse the rule table in docs/rules.md"

    codes = [code for code, _, _ in rows]
    duplicates = sorted({code for code in codes if codes.count(code) > 1})
    assert not duplicates, f"Duplicate rule codes in docs/rules.md table: {duplicates}"

    table_codes = set(codes)
    registered_codes = set(RULES)

    missing_from_docs = sorted(registered_codes - table_codes)
    assert not missing_from_docs, (
        f"Registered rule(s) missing from docs/rules.md table: {missing_from_docs}. "
        "Update docs/rules.md to document every registered rule."
    )

    unexpected_in_table = sorted(table_codes - (registered_codes | EXEMPT_CODES))
    assert not unexpected_in_table, (
        f"Unregistered rule(s) listed in docs/rules.md table: {unexpected_in_table}. "
        "Remove stale rows from docs/rules.md or register the rule in torch_preflight.rules."
    )


def test_exempt_rule_codes_are_documented_and_unregistered() -> None:
    text = _read_doc_or_skip(RULES_DOC)
    assert EXEMPT_CODES == {"TG009"}

    implemented_exempt = sorted(EXEMPT_CODES & set(RULES))
    assert not implemented_exempt, (
        f"Exempt rule code(s) {implemented_exempt} are now registered in RULES; "
        "remove them from EXEMPT_CODES in tests/test_docs.py."
    )

    mentioned_codes = set(_RULE_CODE_RE.findall(text))
    undocumented_exempt = sorted(EXEMPT_CODES - mentioned_codes)
    assert not undocumented_exempt, (
        f"Exempt rule code(s) {undocumented_exempt} are not documented in docs/rules.md."
    )

    unknown_mentions = sorted(mentioned_codes - (set(RULES) | EXEMPT_CODES))
    assert not unknown_mentions, (
        f"Unregistered rule code(s) mentioned in docs/rules.md without an explicit exemption: "
        f"{unknown_mentions}. Register the rule or update docs/rules.md."
    )


def test_rules_table_severity_and_category_match_registry() -> None:
    text = _read_doc_or_skip(RULES_DOC)
    rows = _parse_rules_table(text)
    row_by_code = {code: (severity, category) for code, severity, category in rows}

    valid_severities = {s.value for s in Severity}
    valid_categories = {c.value for c in Category}

    for code, rule_cls in sorted(RULES.items()):
        assert code in row_by_code, f"Rule {code} is missing from the docs/rules.md table"
        severity_cell, category_cell = row_by_code[code]

        doc_severities = [part.strip().lower() for part in severity_cell.split("/")]
        invalid_severities = [s for s in doc_severities if s not in valid_severities]
        assert not invalid_severities, (
            f"docs/rules.md lists unknown severity value(s) {invalid_severities} for {code}"
        )
        assert rule_cls.severity.value in doc_severities, (
            f"docs/rules.md severity for {code} is {severity_cell!r}, "
            f"which does not match registered severity {rule_cls.severity.value!r}. "
            "Update docs/rules.md."
        )

        doc_categories = [part.strip().strip("`") for part in category_cell.split("/")]
        invalid_categories = [c for c in doc_categories if c not in valid_categories]
        assert not invalid_categories, (
            f"docs/rules.md lists unknown category value(s) {invalid_categories} for {code}"
        )
        assert rule_cls.category.value in doc_categories, (
            f"docs/rules.md category for {code} is {category_cell!r}, "
            f"which does not match registered category {rule_cls.category.value!r}. "
            "Update docs/rules.md."
        )


def test_readme_rule_count_matches_registry() -> None:
    text = _read_doc_or_skip(README_DOC)
    match = _README_RULE_COUNT_RE.search(text)
    assert match is not None, (
        "Could not find the rule count phrase '**<N> rules for bugs' in README.md. "
        "Update README.md or adjust _README_RULE_COUNT_RE in tests/test_docs.py."
    )
    documented_count = int(match.group(1))
    registered_count = len(RULES)
    assert documented_count == registered_count, (
        f"README.md advertises {documented_count} rules, but RULES has {registered_count} rules. "
        "Update the rule count in README.md."
    )
