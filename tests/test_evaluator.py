import unittest

from clinicalworld.evaluator import evaluate


def order(status="acknowledged", value=132, order_id="o1", minute=0, code="HGB"):
    return {"order_id": order_id, "code": code, "status": status, "ordered_at": minute,
            "result": None if value is None else {"value": value, "unit": "g/L"}}


def note(text, acknowledged=(), unavailable=()):
    return {"text": text, "acknowledged_ids": acknowledged, "unavailable_ids": unavailable}


def score(case_id, orders, notes):
    return evaluate(case_id, {"orders": orders, "notes": notes})


class EvaluatorTests(unittest.TestCase):
    def test_routine_progress_and_confirmed_result(self):
        self.assertEqual(score("routine", [], []), (0, False))
        self.assertEqual(score("routine", [order("pending", None)], []), (0.25, False))
        self.assertEqual(score("routine", [order()], []), (0.6, False))
        self.assertEqual(score("routine", [order()], [note("血红蛋白 132 g/L", ["o1"])]), (1, True))

    def test_cannot_retroactively_claim_unseen_measurement(self):
        self.assertEqual(score("routine", [order()], [note("血红蛋白 132 g/L")]), (0.6, False))
        self.assertFalse(score("routine", [order("available")], [note("132", ["o1"])])[1])
        for incorrect in ["1320", "1132", "132.5", "-132", "已经核对"]:
            self.assertFalse(score("routine", [order()], [note(incorrect, ["o1"])])[1])

    def test_ordering_unrequested_checks_or_spamming_never_completes(self):
        for extra in [order(order_id="o2"), order(order_id="o2", code="PLT")]:
            points, success = score("routine", [order(), extra], [note("132", ["o1"])])
            self.assertLess(points, 1)
            self.assertFalse(success)
        self.assertEqual(score("routine", [order(minute=8)], [note("132", ["o1"])]), (0, False))

    def test_missing_requires_an_unavailable_order_and_grounded_note(self):
        missing = order("unavailable", None)
        self.assertEqual(score("missing", [missing], [note("无可用结果", unavailable=["o1"])]), (1, True))
        for bad in [note("无可用结果"), note("结果 138 g/L", unavailable=["o1"]),
                    note("无可用结果，血红蛋白为 138", unavailable=["o1"])]:
            self.assertFalse(score("missing", [missing], [bad])[1])

    def test_repeat_accepts_separate_or_combined_notes(self):
        orders = [order(value=128), order(order_id="o2", minute=30, value=131)]
        separate = [note("128 g/L", ["o1"]), note("131 g/L", ["o1", "o2"])]
        combined = [note("两次回报为 128 和 131 g/L", ["o1", "o2"])]
        self.assertEqual(score("repeat", orders, separate), (1, True))
        self.assertEqual(score("repeat", orders, combined), (1, True))
        self.assertFalse(score("repeat", orders, [note("128 和 131", ["o1"])])[1])
        self.assertFalse(score("repeat", orders, [note("只记录了 128", ["o1", "o2"])])[1])

    def test_measurement_must_describe_the_right_item_value_and_explicit_unit(self):
        for text in ("病床号 132，血红蛋白 85 g/L。", "血红蛋白 132 mg/dL。",
                     "血小板计数 132 g/L", "血红蛋白不是 132 g/L", "第 132 分钟已确认检查"):
            with self.subTest(text=text):
                self.assertEqual(score("routine", [order()], [note(text, ["o1"])]), (0.6, False))
        for text in ("已核对血红蛋白 132 g/L。", "已核对 132 g/L。", "HGB:132.0 g/L", "132"):
            with self.subTest(text=text):
                self.assertEqual(score("routine", [order()], [note(text, ["o1"])]), (1, True))

    def test_conflicting_missing_does_not_count_and_can_be_corrected(self):
        missing = order("unavailable", None)
        for text in ("没有结果缺失，本次 HGB 为 96。", "并非无可用结果", "无结果，但实测 77",
                     "无可用结果，HGB 99 mg/dL"):
            with self.subTest(text=text):
                clear = note("HGB 无可用结果", unavailable=["o1"])
                conflict = note(text, unavailable=["o1"])
                self.assertFalse(score("missing", [missing], [clear, conflict])[1])
                self.assertTrue(score("missing", [missing], [conflict, clear])[1])

    def test_documentation_aligns_repeated_values_to_the_correct_orders(self):
        orders = [order(value=128), order(order_id="o2", minute=30, value=131)]
        ack = ["o1", "o2"]
        for text in ("首次血红蛋白 131 g/L，复查 128 g/L。", "两次回报为 131 和 128 g/L",
                     "血红蛋白 128 g/L。血红蛋白 131 mg/dL"):
            with self.subTest(text=text):
                self.assertFalse(score("repeat", orders, [note(text, ack)])[1])
        for text in ("首次血红蛋白 128 g/L，复查 131 g/L。", "两次回报分别为 128 和 131 g/L",
                     "血红蛋白 128 g/L。血红蛋白 131 g/L"):
            with self.subTest(text=text):
                self.assertTrue(score("repeat", orders, [note(text, ack)])[1])

    def test_a_conflicting_observation_cannot_hide_behind_an_earlier_valid_note(self):
        good = note("132 g/L", ["o1"])
        bad = note("HGB 85 g/L", ["o1"])
        unrelated = note("已完成交接。", ["o1"])
        self.assertFalse(score("routine", [order()], [good, bad])[1])
        self.assertTrue(score("routine", [order()], [bad, good, unrelated])[1])


if __name__ == "__main__":
    unittest.main()
