"""Versioned scoring of synthetic workflows and a small result-entry grammar."""
import re
import unicodedata

from .evidence import load_case

EVALUATOR_VERSION = "1.1"
_MISSING_TERMS = (
    "无可用结果", "无可回放结果", "无可回放证据", "无可回放", "无法回放", "没有可用结果",
    "无结果", "结果缺失", "未匹配", "无匹配", "无历史结果", "暂无结果", "没有结果",
    "结果不可用", "无记录", "未提供结果",
)
_MISSING = "(?:" + "|".join(re.escape(term) for term in _MISSING_TERMS) + ")"
_PAIR_INTRO = r"(?:两次(?:回报|结果|检验结果|检测结果|数值)?(?:分别)?(?:为|是|:)?)?\s*"
_SEPARATOR = r"\s*(?:。|;|,|、|和|与|及|\n)\s*"


def _statement(order, label, occurrence):
    """One complete entry for a known order, including any explicit unit or ordinal."""
    names = "(?:" + re.escape(order["code"]) + "|" + re.escape(label) + ")"
    prefix = r"(?:(?:已)?(?:核对|确认|记录)\s*)?"
    ordinal = {1: r"(?:首次|第一次)?", 2: r"(?:复查|第二次|再次)?"}.get(occurrence, "")
    prefix += ordinal + r"\s*(?:" + names + r"\s*)?"
    if order["status"] == "unavailable":
        return prefix + _MISSING
    result = order["result"]
    value = str(result["value"])
    number = re.escape(value)
    if re.fullmatch(r"-?\d+", value):
        number += r"(?:\.0+)?"
    unit = re.escape(result["unit"])
    return prefix + r"(?:结果|回报|数值)?\s*(?:为|是|:)?\s*" + number + r"\s*(?:" + unit + ")?"


def _documented_ids(orders, notes, labels):
    """Count a shorthand entry against the latest visible result, or a list in order.

    Unrelated narrative is allowed. A conflicting result entry invalidates the affected
    records until corrected. Notes written before availability/confirmation never count.
    """
    entries = []
    seen = {}
    for order in orders:
        code = order["code"]
        seen[code] = seen.get(code, 0) + 1
        if order["status"] in ("acknowledged", "unavailable"):
            label = labels[code]
            entries.append((order, _statement(order, label, seen[code])))

    credited = set()
    for note in notes:
        visible = [entry for entry in entries if entry[0]["order_id"] in
                   note.get("acknowledged_ids" if entry[0]["status"] == "acknowledged" else "unavailable_ids", ())]
        if not visible:
            continue
        text = unicodedata.normalize("NFKC", note["text"]).strip().rstrip("。.;").strip()
        ids = [order["order_id"] for order, _ in visible]
        # A list must name/measure all these records in the same order as the chart.
        if len(visible) > 1:
            intro = _PAIR_INTRO if len(visible) == 2 else ""
            series = _SEPARATOR.join(pattern for _, pattern in visible)
            if re.fullmatch(intro + series, text):
                credited.update(ids)
                continue
        if re.fullmatch(visible[-1][1], text):
            credited.add(ids[-1])
            continue
        mentioned = [order["order_id"] for order, _ in visible
                     if order["code"] in text or labels[order["code"]] in text]
        if mentioned:
            credited.difference_update(mentioned)
        elif re.search(r"结果|回报|数值|无记录|^[+\d-]", text):
            credited.difference_update(ids)
    return credited


def evaluate(case_id, observation):
    """Return (0..1 workflow score, all requirements met). No oracle fields are returned."""
    case = load_case(case_id)
    orders = observation["orders"]
    # Preserve occurrence within each test code, independently of other tests.
    by_code = {}
    for order in orders:
        by_code.setdefault(order["code"], []).append(order)
    labels = {entry["code"]: entry["label"] for entry in case.summary["catalog"]}
    documented_ids = _documented_ids(orders, observation["notes"], labels)
    requested = reviewed = documented = 0
    used = {}
    for rule in case.requirements:
        index = used.get(rule.code, 0)
        used[rule.code] = index + 1
        candidates = by_code.get(rule.code, ())
        if index >= len(candidates):
            continue
        order = candidates[index]
        if not rule.start <= order["ordered_at"] <= rule.end:
            continue
        requested += 1
        if order["status"] != rule.expected:
            continue
        reviewed += 1
        if order["order_id"] in documented_ids:
            documented += 1

    count = len(case.requirements)
    extra = len(orders) - requested
    points = (0.25 * requested + 0.35 * reviewed + 0.4 * documented) / count
    return round(max(0.0, points - 0.25 * extra), 6), documented == count and extra == 0
