"""별도 실험 환경에서 python -m unittest -v test_audit_retrieval 로 검증함."""
import unittest
from unittest.mock import Mock, patch

from app.schemas.chat.chat import AuditFact
from app.services.chat.chat import generate_chat_answer
from app.services.chat.chat_prompts import build_grounding_items
from retrieval_lab import ARTICLES, FAULTS, QUESTIONS, TOP_K, compare, indexes, retrieve


class RetrievalTests(unittest.TestCase):
    def test_ten_queries_preserve_candidates_without_network(self):
        with patch("socket.socket.connect", side_effect=AssertionError("network forbidden")) as socket:
            report = compare(repeats=2)
            socket.assert_not_called()
        self.assertEqual(len(ARTICLES), 10)
        self.assertEqual(len({q for q, _ in QUESTIONS}), 10)
        self.assertEqual(report["runs_per_path"], 20)
        self.assertEqual(report["same_set"], 10)
        self.assertEqual(report["stable_equal"], 10)
        # 동점 순서는 NumPy 정렬 구현에 따라 달라질 수 있음.
        tied = next(r for r in report["rows"] if r["expected"] == "F")
        self.assertCountEqual(tied["chain"], ["F", "I"])
        self.assertAlmostEqual(tied["scores"]["chain"]["F"], tied["scores"]["chain"]["I"])
        matches = 9 + int(tied["chain"] == tied["direct"])
        self.assertEqual(report["top1_equal"], matches)
        self.assertEqual(report["ordered_equal"], matches)
        self.assertEqual(report["top1_correct"], {"direct": 10, "chain": matches})
        self.assertTrue(any(len(r["direct"]) > 1 for r in report["rows"]))
        for row in report["rows"]:
            self.assertLessEqual(len(row["direct"]), TOP_K)
            self.assertEqual(len(row["direct"]), len(set(row["direct"])))

    def test_same_cosine_scores_and_citation_order(self):
        with indexes() as (paths, _):
            for query, key in QUESTIONS:
                with self.subTest(query=query):
                    direct, chain = [retrieve(path, query) for path in paths.values()]
                    self.assertCountEqual(direct.ids, chain.ids)
                    if key != "F":
                        self.assertEqual(direct.ids, chain.ids)
                    self.assertEqual(direct.ids[0], key)
                    lookup = {a.article_no: a for a in chain.request.law_articles}
                    for left in direct.request.law_articles:
                        right = lookup[left.article_no]
                        self.assertAlmostEqual(left.similarity, right.similarity, places=6)
                        self.assertEqual(right.summary, ARTICLES[left.article_no])

    def test_ties_compare_sets_not_implementation_order(self):
        with indexes() as (paths, _):
            for search in paths.values():
                result = retrieve(search, "모델")
                self.assertCountEqual(result.ids, ["A", "B"])
                first, second = result.request.law_articles
                self.assertAlmostEqual(first.similarity, second.similarity)

    def test_threshold_is_inclusive(self):
        result = retrieve(lambda _: [("B", 0.30), ("C", 0.29999)], "경계")
        self.assertEqual(result.ids, ("B",))

    def test_no_match_is_distinct_from_error(self):
        with indexes() as (paths, state):
            for name, search in paths.items():
                for fault in (None, *FAULTS):
                    with self.subTest(path=name, fault=fault):
                        state["fault"] = fault
                        query = QUESTIONS[0][0] if fault else "해양 생태계"
                        result = retrieve(search, query)
                        self.assertEqual(result.status, "embedding_error" if fault else "empty")
                        self.assertFalse(result.ids)
                        llm = Mock(side_effect=AssertionError("unexpected completion"))
                        answer = generate_chat_answer(result.request, complete_fn=llm)
                        llm.assert_not_called()
                        self.assertEqual(answer.grounding_status, "NOT_GROUNDED")
                        self.assertEqual(answer.citations, [])
                        state["fault"] = None
                        self.assertEqual(retrieve(search, QUESTIONS[0][0]).ids[0], "A")

    def test_other_evidence_survives_failed_search(self):
        with indexes() as (paths, state):
            state["fault"] = "timeout"
            for search in paths.values():
                request = retrieve(search, QUESTIONS[0][0]).request
                request.audit_facts.append(AuditFact(reference="FIXTURE", value="0.21"))
                items = build_grounding_items(request)
                self.assertEqual([i.citation.type for i in items], ["AUDIT_METRIC"])

    def test_programming_errors_are_not_hidden(self):
        with self.assertRaises(KeyError):
            retrieve(Mock(side_effect=KeyError("invalid lookup")), "표본")


if __name__ == "__main__":
    unittest.main()
