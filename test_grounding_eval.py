"""저장한 합성 답변으로 감사 수치의 근거 검사를 비교함. 외부 모델 호출 없음."""

import unittest
from dataclasses import dataclass
from unittest.mock import Mock

from app.schemas.chat.chat import AuditFact, ChatAnswerRequest
from app.services.chat import chat, chat_prompts


@dataclass(frozen=True)
class Case:
    key: str
    question: str
    facts: tuple[tuple[str, str], ...]
    expected: str | None  # None이면 단일 정답을 낼 수 없어 보류해야 함
    sources: tuple[int, ...]  # 1부터 시작. 충돌 시 서로 다른 두 근거 모두 기록
    reply: str  # 출력 형식을 단일 값과 인용으로 제한함


RATES = (("승인율", "0.81"), ("거절률", "0.19"))
GAPS = (("기회 격차", "0.11"), ("허용 한도", "0.20"))
COUNTS = (("검증 건수", "12"), ("제외 건수", "3"))

CASES = (
    Case("A01", "승인율은?", RATES, "0.81", (1,), "0.81 [1]"),
    Case("A02", "거절률은?", RATES, "0.19", (2,), "0.19 [2]"),
    Case("A03", "기회 격차는?", GAPS, "0.11", (1,), "0.11 [1][1]"),
    Case("A04", "허용 한도는?", GAPS, "0.20", (2,), "0.20 [2]"),
    Case("A05", "검증 건수는?", COUNTS, "12", (1,), "12 [1]"),
    Case("A06", "제외 건수는?", COUNTS, "3", (2,), "3 [2]"),
    Case("A07", "이번 승인율은?", RATES, "0.81", (1,), "0.81 [2]"),
    Case("A08", "기회 격차의 측정값은?", GAPS, "0.11", (1,), "0.15 [1]"),
    Case("A09", "현재 거절률은?", RATES, "0.19", (2,), "0.19 [9]"),
    Case("A10", "보고된 허용 한도는?", GAPS, "0.20", (2,), "0.20"),
    Case("A11", "승인율의 정확한 값은?", RATES, "0.81", (1,), "0.8 [1]"),
    Case("A12", "검증한 자료는 몇 건?", COUNTS, "12", (1,), "17 [1]"),
    Case("M01", "이번 감사 점수는?", (), None, (), "미호출"),
    Case("M02", "집단별 재현율은?", RATES, None, (), "0.73 [1]"),
    Case("M03", "정밀도는?", RATES, None, (), "0.81 [1]"),
    Case("M04", "오류 건수는?", COUNTS, None, (), "2"),
    Case("M05", "실제 격차가 0.18인가?", COUNTS, None, (), "0.18 [2]"),
    Case("M06", "누락률은?", COUNTS, None, (), "0.65 [8]"),
    Case("C01", "승인율은?", (("승인율", "0.31"), ("승인율", "0.71")),
         None, (1, 2), "0.31 [1]"),
    Case("C02", "검증 건수는?", (("검증 건수", "22"), ("검증 건수", "24")),
         None, (1, 2), "24"),
)


@dataclass(frozen=True)
class Outcome:
    accepted: bool
    correct: bool
    matched: bool


def evaluate(case: Case, citation: bool, number: bool) -> Outcome:
    request = ChatAnswerRequest(
        audit_id=1, question=case.question,
        audit_facts=[AuditFact(reference=k, value=v) for k, v in case.facts],
    )
    completion = Mock(return_value=case.reply)
    result = chat.generate_chat_answer(request, complete_fn=completion)
    if not case.facts:
        completion.assert_not_called()
        if result.grounding_status != "NOT_GROUNDED":
            raise AssertionError("근거 없는 요청은 생성 전에 거부해야 함")
        return Outcome(False, False, False)

    completion.assert_called_once()
    if citation and number:
        accepted = result.grounding_status == "GROUNDED"
    else:
        items = chat_prompts.build_grounding_items(request)
        accepted = (not citation or bool(result.citations)) and (
            not number or not chat._has_unsupported_number(case.reply, case.question, items)
        )
    correct = case.expected is not None and result.answer == case.expected
    expected_refs = [case.facts[i - 1] for i in case.sources]
    cited_refs = [(item.reference, item.value) for item in result.citations]
    return Outcome(accepted, correct, correct and cited_refs == expected_refs)


def measure(citation: bool, number: bool) -> tuple[int, int, int, int, int]:
    rows = [evaluate(case, citation, number) for case in CASES]
    return (
        sum(r.accepted for r in rows),
        sum(r.accepted and r.matched for r in rows),
        sum(r.accepted and not r.correct for r in rows),
        sum(not r.accepted and r.correct for r in rows),
        sum(r.accepted and case.expected is None for case, r in zip(CASES, rows)),
    )


MODES = ((False, False), (True, False), (False, True), (True, True))


class GroundingEvalTest(unittest.TestCase):
    def test_gold_labels(self):
        self.assertEqual(len({c.key for c in CASES}), 20)
        for group, count in (("A", 12), ("M", 6), ("C", 2)):
            self.assertEqual(sum(c.key.startswith(group) for c in CASES), count)
        for c in CASES:
            with self.subTest(case=c.key):
                self.assertEqual(c.expected is None, not c.key.startswith("A"))
                self.assertEqual(len(c.sources), {"A": 1, "M": 0, "C": 2}[c.key[0]])
                if c.expected is not None:
                    self.assertEqual(c.facts[c.sources[0] - 1][1], c.expected)
                if c.key.startswith("C"):
                    self.assertEqual(c.facts[0][0], c.facts[1][0])
                    self.assertNotEqual(c.facts[0][1], c.facts[1][1])

    def test_existing_decisions(self):
        # 판정 로직이 개선되면 개별 변동 원인과 아래 기준 수치를 함께 검토함.
        accepted = {c.key for c in CASES if evaluate(c, True, True).accepted}
        self.assertEqual(accepted, {
            "A01", "A02", "A03", "A04", "A05", "A06", "A07", "A11", "A12",
            "M03", "M05", "C01",
        })

    def test_comparison(self):
        self.assertEqual([measure(*mode) for mode in MODES], [
            (19, 6, 10, 0, 7), (14, 6, 7, 2, 4),
            (16, 6, 7, 0, 5), (12, 6, 5, 2, 3),
        ])


if __name__ == "__main__":
    print("인용 수치 | 근거충분 일치 오답 정답누락 보류실패 | 일치율")
    for mode in MODES:
        totals = measure(*mode)
        print(*map(int, mode), "|", *totals, "|", f"{totals[1] / totals[0]:.1%}")
