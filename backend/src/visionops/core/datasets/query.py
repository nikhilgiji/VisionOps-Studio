"""Safe SQL-like Dataset Query Language evaluator (VO-038).

Supports clauses joined by AND / OR with operators: =, !=, >, >=, <, <=, CONTAINS.
Never uses Python eval().
"""

from __future__ import annotations

import re
from typing import Any

_CLAUSE_RE = re.compile(
    r"^\s*([a-zA-Z_][a-zA-Z0-9_.]*)\s*(=|!=|>=|<=|>|<|CONTAINS)\s*(.+?)\s*$",
    re.IGNORECASE,
)


def _parse_literal(raw: str) -> Any:
    val = raw.strip()
    if (val.startswith("'") and val.endswith("'")) or (val.startswith('"') and val.endswith('"')):
        return val[1:-1]
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    if val.lower() == "null":
        return None
    try:
        return int(val) if "." not in val else float(val)
    except ValueError:
        return val


def _get_field(record: dict[str, Any], field_path: str) -> Any:
    cur: Any = record
    for part in field_path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _eval_clause(record: dict[str, Any], clause: str) -> bool:
    m = _CLAUSE_RE.match(clause)
    if not m:
        raise ValueError(f"Invalid query clause: {clause!r}")
    field, op, raw_val = m.group(1), m.group(2).upper(), m.group(3)
    left = _get_field(record, field)
    right = _parse_literal(raw_val)

    if op == "=":
        return left == right
    if op == "!=":
        return left != right
    if op == "CONTAINS":
        if left is None:
            return False
        if isinstance(left, (list, tuple, set)):
            return right in left
        return str(right).lower() in str(left).lower()
    if left is None or right is None:
        return False
    if op == ">":
        return left > right
    if op == ">=":
        return left >= right
    if op == "<":
        return left < right
    if op == "<=":
        return left <= right
    raise ValueError(f"Unsupported operator: {op!r}")


def filter_records_by_query(records: list[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    """Filter a list of dataset/QC records using a safe SQL-like WHERE expression."""
    q = query.strip()
    if not q:
        return list(records)

    or_groups = [g.strip() for g in re.split(r"\s+OR\s+", q, flags=re.IGNORECASE) if g.strip()]
    parsed_groups = [
        [c.strip() for c in re.split(r"\s+AND\s+", group, flags=re.IGNORECASE) if c.strip()]
        for group in or_groups
    ]

    matched: list[dict[str, Any]] = []
    for rec in records:
        if any(all(_eval_clause(rec, clause) for clause in and_clauses) for and_clauses in parsed_groups):
            matched.append(rec)
    return matched
