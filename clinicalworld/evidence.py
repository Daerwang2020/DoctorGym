"""Server-side, read-only adapter for the packaged synthetic case format."""
import json
import re
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

_CASES = Path(__file__).with_name("cases")
_RESULT_FIELDS = ("observed_at", "released_at", "label", "value", "unit", "source")


def _window(values):
    if (not isinstance(values, list) or len(values) != 2
            or not all(type(value) is int for value in values)
            or not 0 <= values[0] <= values[1]):
        raise ValueError("检验请求窗口无效")
    return tuple(values)


@dataclass(frozen=True)
class Requirement:
    code: str
    start: int
    end: int
    expected: str


class SyntheticCase:
    def __init__(self, record):
        if record["schema_version"] != 1 or record["source"] != "synthetic":
            raise ValueError("不支持的合成病例格式")
        self.sequence = record["sequence"]
        self._summary = {key: record[key] for key in
                         ("case_id", "case_version", "source", "title", "patient", "brief")}
        self._summary["catalog"] = [
            {"code": item["code"], "label": item["label"]} for item in record["catalog"]
        ]
        codes = [item["code"] for item in self._summary["catalog"]]
        if not codes or len(set(codes)) != len(codes):
            raise ValueError("检验目录为空或有重复代码")
        self._records = []
        for row in record["evidence"]:
            start, end = _window(row["request_window"])
            result = {key: row["result"][key] for key in _RESULT_FIELDS}
            if (row["code"] not in codes or type(row["occurrence"]) is not int
                    or row["occurrence"] < 1 or result["source"] != "synthetic"
                    or type(result["observed_at"]) is not int
                    or type(result["released_at"]) is not int
                    or not 0 <= result["observed_at"] <= result["released_at"]):
                raise ValueError("合成证据来源、时间、次数或项目有误")
            self._records.append((row["code"], row["occurrence"], start, end, result))
        requirements = []
        for rule in record["rubric"]:
            if rule["code"] not in codes or rule["expected"] not in {"acknowledged", "unavailable"}:
                raise ValueError("评分规则包含未知项目或状态")
            requirements.append(Requirement(rule["code"], *_window(rule["request_window"]), rule["expected"]))
        if not requirements:
            raise ValueError("病例必须有评分条件")
        self.requirements = tuple(requirements)

    @property
    def summary(self):
        # The allowlist also applies to nested catalog entries. New private fields
        # in a fixture must never become public by default.
        return deepcopy(self._summary)

    def match(self, code, ordered_at, occurrence):
        """Resolve one candidate for the runtime. Never publish this result directly."""
        if type(occurrence) is not int or occurrence < 1 or type(ordered_at) is not int:
            return None
        matches = [
            result for item, ordinal, start, end, result in self._records
            if item == code and ordinal == occurrence and start <= ordered_at <= end
            and ordered_at <= result["observed_at"]
        ]
        # Ambiguous same-time matches are unavailable for strict replay.
        return deepcopy(matches[0]) if len(matches) == 1 else None


def load_case(case_id):
    if not isinstance(case_id, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", case_id):
        raise KeyError("未知病例")
    return _read_case(case_id)


@lru_cache(maxsize=128)
def _read_case(case_id):
    try:
        record = json.loads((_CASES / (case_id + ".json")).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise KeyError("未知病例") from exc
    if record["case_id"] != case_id:
        raise ValueError("病例文件名与编号不一致")
    return SyntheticCase(record)


def list_cases():
    cases = sorted(
        (load_case(path.stem) for path in _CASES.glob("*.json") if not path.name.startswith(".")),
        key=lambda case: (case.sequence, case.summary["case_id"]),
    )
    return [case.summary for case in cases]
