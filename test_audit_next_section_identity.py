"""Offline experiment on synthetic sections. No external calls or schema changes."""
import json
import unittest
from collections import Counter, defaultdict
from dataclasses import dataclass, replace

from app.schemas.chat.chat import (
    ChatAnswerRequest,
    ChatAnswerResponse,
    Citation,
    ReportSection,
)
from app.schemas.report.report_narrative import build_narratives
from app.services.chat.chat import _parse_citations, generate_chat_answer
from app.services.chat.chat_prompts import build_grounding_items

Identity = tuple[str, str]
FIXTURES = (
    ("BIAS_REPORT", "COMPLIANCE_REPORT", "overview", "scope", "개요", "적용 범위"),
    ("COMPLIANCE_REPORT", "IMPROVEMENT_GUIDE", "results", "limits", "점검 결과", "제약 사항"),
    ("IMPROVEMENT_GUIDE", "BIAS_REPORT", "summary", "next_steps", "요약", "후속 작업"),
)


@dataclass(frozen=True)
class Example:
    family: str
    request: ChatAnswerRequest
    raw_answer: str
    expected: tuple[Identity, ...]


def section(kind, key, title):
    (item,) = build_narratives({key: f"합성 서술 {kind}/{key}"}, {key: title})
    return ReportSection(report_type=kind, **item.model_dump())


def examples():
    # Gold identities are specified before building a response. The mock answer
    # cites B then A, independently of where they appear in the request.
    for kind, other, key, alt, title, subtitle in FIXTURES:
        a = section(kind, key, title)
        for family, b, b_id in (
            ("same_title", section(kind, alt, title), (kind, alt)),
            ("same_key", section(other, key, title), (other, key)),
            ("distinct", section(kind, alt, subtitle), (kind, alt)),
            ("repeat", section(kind, alt, subtitle), None),
        ):
            if b_id is None:
                # Two slots describe A. B is an uncited decoy.
                rows, markers, gold = [a, a, b], (1, 1, 2), ((kind, key),)
            else:
                rows, markers, gold = [a, b], (2, 1), (b_id, (kind, key))
            for reverse in (False, True):
                request = ChatAnswerRequest(
                    audit_id=7, question="어느 부분을 인용했나요?",
                    report_sections=rows[::-1] if reverse else rows,
                )
                indices = [len(rows) + 1 - i if reverse else i for i in markers]
                answer = "참고한 근거임 " + "".join(f"[{i}]" for i in indices)
                yield Example(family, request, answer, gold)


class TrialCitation(Citation):
    report_type: str
    section_key: str


class TrialResponse(ChatAnswerResponse):
    citations: list[TrialCitation]


def trial(request, raw_answer, response):
    """Attach input keys before parsing. Restricted to report-only test requests."""
    if request.audit_facts or request.law_articles:
        raise ValueError("report-only experiment")
    items = []
    sources = {}
    for item, row in zip(build_grounding_items(request), request.report_sections, strict=True):
        identity = row.report_type, row.section_key
        if sources.setdefault(identity, row) != row:
            raise ValueError("conflicting versions of one section")
        if not item.block.endswith(row.content):
            raise ValueError("unexpected evidence order")
        citation = TrialCitation(
            **item.citation.model_dump(), report_type=row.report_type, section_key=row.section_key
        )
        items.append(replace(item, citation=citation))

    unique = {}
    for citation in _parse_citations(raw_answer, items):
        unique.setdefault((citation.report_type, citation.section_key), citation)
    return TrialResponse(**response.model_dump(exclude={"citations"}), citations=list(unique.values()))


def responses(example):
    baseline = generate_chat_answer(example.request, complete_fn=lambda *_a, **_k: example.raw_answer)
    return baseline, trial(example.request, example.raw_answer, baseline)


def score(example, response):
    """Resolve only from the returned fields and request. Never use marker order as a key."""
    lookup = defaultdict(set)
    for row in example.request.report_sections:
        lookup[f"{row.report_type} {row.title}"].add((row.report_type, row.section_key))

    resolved = []
    ambiguous = set()
    for citation in response.citations:
        candidates = lookup[citation.reference]
        if isinstance(citation, TrialCitation):
            candidates = candidates & {(citation.report_type, citation.section_key)}
        if len(candidates) == 1:
            resolved.append(next(iter(candidates)))
        elif len(candidates) > 1:
            ambiguous.add(citation.reference)
    counts = Counter(
        requests=1, expected=len(example.expected), returned=len(response.citations),
        recovered=len(set(resolved) & set(example.expected)), collisions=len(ambiguous),
        repeats=len(resolved) - len(set(resolved)),
        exact=int(tuple(resolved) == example.expected and len(response.citations) == len(resolved)),
    )
    return counts


def report():
    result = {}
    for example in examples():
        rows = result.setdefault(example.family, {"existing": Counter(), "trial": Counter()})
        for name, before in zip(("existing", "trial"), responses(example), strict=True):
            after = type(before).model_validate_json(before.model_dump_json())
            if before != after or score(example, before) != score(example, after):
                raise AssertionError("citation changed during JSON round trip")
            rows[name].update(score(example, after))
    return result


class IdentityTests(unittest.TestCase):
    def test_existing_collisions_and_repetition(self):
        results = report()
        self.assertEqual(set(results), {"same_title", "same_key", "distinct", "repeat"})
        for family, rows in results.items():
            row = rows["existing"]
            self.assertEqual(row["requests"], 6)
            self.assertEqual(row["collisions"], 6 if family == "same_title" else 0)
            self.assertEqual(row["repeats"], 6 if family == "repeat" else 0)
            self.assertEqual(row["recovered"], 0 if family == "same_title" else row["expected"])
            self.assertEqual(row["exact"], 6 if family in ("same_key", "distinct") else 0)

    def test_trial_retains_first_citation_order_and_keys(self):
        for example in examples():
            with self.subTest(family=example.family, markers=example.raw_answer):
                original, enriched = responses(example)
                self.assertEqual(original.answer, enriched.answer)
                self.assertEqual(original.grounding_status, enriched.grounding_status)
                actual = TrialResponse.model_validate_json(enriched.model_dump_json())
                self.assertEqual(tuple((c.report_type, c.section_key) for c in actual.citations),
                                 example.expected)
                self.assertEqual(score(example, actual)["exact"], 1)
                self.assertTrue(all(c.type == "REPORT_SECTION" for c in actual.citations))

    def test_conflicting_versions_not_silently_combined(self):
        example = next(examples())
        original, _ = responses(example)
        row = example.request.report_sections[0]
        changed = row.model_copy(update={"content": "다른 서술"})
        request = example.request.model_copy(update={"report_sections": [row, changed]})
        with self.assertRaisesRegex(ValueError, "conflicting versions"):
            trial(request, example.raw_answer, original)

    def test_missing_and_repeated_markers(self):
        example = next(examples())
        for answer, count in (("번호 없음", 0), ("근거 [99]", 0), ("인용 [1][1][99]", 1)):
            for response in responses(replace(example, raw_answer=answer)):
                self.assertEqual(len(response.citations), count)
                self.assertNotIn("[", response.answer)

    def test_production_schema_unchanged(self):
        self.assertNotIn("section_key", Citation.model_fields)
        self.assertNotIn("report_type", Citation.model_fields)

    def test_trial_rejects_mixed_evidence(self):
        example = next(examples())
        original, _ = responses(example)
        data = example.request.model_dump()
        data["audit_facts"] = [{"reference": "test_metric"}]
        with self.assertRaisesRegex(ValueError, "report-only"):
            trial(ChatAnswerRequest.model_validate(data), example.raw_answer, original)


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
