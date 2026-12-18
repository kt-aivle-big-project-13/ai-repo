"""합성 조항을 이용한 오프라인 검색 비교. 서비스 경로에서는 사용하지 않음."""
import json
import math
import statistics
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter_ns

import httpx
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langsmith import tracing_context

from app.core.config import Settings
from app.schemas.chat.chat import ChatAnswerRequest, LawArticle
from app.services.chat.chat_prompts import build_grounding_items
from app.services.chat.embedding import EmbeddingRequestError, generate_embedding

TOP_K = 3
MIN_SIMILARITY = 0.30
# 실제 법령이나 법률 해석을 포함하지 않은 가상 문서임.
ARTICLES = {
    "A": "모델 등록 시 버전과 담당자를 기록",
    "B": "모델 변경 시 승인 이력을 기록",
    "C": "학습 데이터 출처와 수집 목적을 기록",
    "D": "개인정보 보관 기간과 삭제 절차를 관리",
    "E": "집단별 편향 지표와 격차를 점검",
    "F": "오류 신고 접수와 재검토 결과를 통지",
    "G": "감사 보고서 보관 위치와 접근 권한을 관리",
    "H": "장애 대응 절차와 복구 이력을 기록",
    "I": "예측 결과 설명과 주요 변수를 제공",
    "J": "배포 후 성능 저하와 데이터 변화를 점검",
}
QUESTIONS = (
    ("모델 등록 담당자는 어디에 남기나요?", "A"),
    ("모델 등록 이후 변경 승인 이력은?", "B"),
    ("학습 데이터 출처를 남기는 기준은?", "C"),
    ("개인정보 보관 기간과 삭제 방법은?", "D"),
    ("집단별 편향 격차를 확인하려면?", "E"),
    ("오류 신고 재검토 결과 설명과 주요 절차는?", "F"),
    ("감사 보고서 보관 기간과 삭제 관련 접근 권한은?", "G"),
    ("장애 대응과 복구 절차는?", "H"),
    ("예측 결과의 주요 변수를 설명하려면?", "I"),
    ("배포 뒤 데이터 변화와 성능 저하는?", "J"),
)
FAULTS = ("timeout", "http_503", "missing_vector", "wrong_dimension")
# 모의 임베딩은 공백 단어의 출현 여부만 사용함. 정답과 질문은 사전에 넣지 않음.
VOCAB = sorted(set(" ".join(ARTICLES.values()).split()))


def mock_response(request, fault):
    if fault == "timeout":
        raise httpx.ReadTimeout("simulated", request=request)
    if fault == "http_503":
        return httpx.Response(503, json={})
    if fault == "missing_vector":
        return httpx.Response(200, json={"data": []})
    words = set(json.loads(request.content)["input"].split())
    vector = [float(term in words) for term in VOCAB]
    vector.append(float(not any(vector)))  # 미등록 질의의 전용 축임.
    if fault == "wrong_dimension":
        vector.pop()
    return httpx.Response(200, json={"data": [{"embedding": vector}]})


class LocalEmbeddings(Embeddings):
    def __init__(self, client):
        self.client = client
        self.settings = Settings(
            _env_file=None, openai_api_key="offline", openai_embedding_model="fixture",
            openai_base_url="https://embedding.example.invalid",
        )

    def embed_query(self, text):
        vector = generate_embedding(text, client=self.client, settings=self.settings).embedding
        if len(vector) != len(VOCAB) + 1:
            raise EmbeddingRequestError("unexpected dimension")
        return vector

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


def direct_index(encoder):
    vectors = dict(zip(ARTICLES, encoder.embed_documents(list(ARTICLES.values())), strict=True))

    def search(query):
        q = encoder.embed_query(query)
        qnorm = math.hypot(*q)
        scores = []
        for key, vector in vectors.items():
            dot = sum(a * b for a, b in zip(q, vector, strict=True))
            scores.append((key, dot / (qnorm * math.hypot(*vector))))
        return sorted(scores, key=lambda pair: -pair[1])[:TOP_K]

    return search


def chain_index(encoder):
    store = InMemoryVectorStore(encoder)
    store.add_documents([Document(id=k, page_content=v) for k, v in ARTICLES.items()])

    def search(query):
        return [(doc.id, float(score))
                for doc, score in store.similarity_search_with_score(query, k=TOP_K)]

    return search


@dataclass(frozen=True)
class Result:
    status: str
    ids: tuple[str, ...]
    request: ChatAnswerRequest


def retrieve(search, query):
    # 두 경로 모두 검색한 뒤 동일한 최소 점수와 장애 처리 규칙을 적용함.
    try:
        hits = [(key, score) for key, score in search(query) if score >= MIN_SIMILARITY]
        status = "ok" if hits else "empty"
    except EmbeddingRequestError:
        hits, status = [], "embedding_error"
    articles = [LawArticle(law_name="가상규정", article_no=key, summary=ARTICLES[key],
                           similarity=score) for key, score in hits]
    request = ChatAnswerRequest(audit_id=1, question=query, law_articles=articles)
    ids = tuple(key for key, _ in hits)
    # AI 서버의 실제 근거 조립 경로에서 순서와 문서 ID 보존을 확인함.
    refs = [item.citation.reference for item in build_grounding_items(request)]
    if refs != [f"가상규정 {key}" for key in ids]:
        raise AssertionError("citation mismatch")
    return Result(status, ids, request)


@contextmanager
def indexes():
    state = {"fault": None}
    transport = httpx.MockTransport(lambda req: mock_response(req, state["fault"]))
    with tracing_context(enabled=False), httpx.Client(transport=transport, trust_env=False) as client:
        encoder = LocalEmbeddings(client)
        yield {"direct": direct_index(encoder), "chain": chain_index(encoder)}, state


def compare(repeats=20):
    if repeats < 1:
        raise ValueError("positive repeats required")
    with indexes() as (paths, state):
        rows = []
        elapsed = {name: [] for name in paths}
        for question, expected in QUESTIONS:
            initial = {name: retrieve(search, question) for name, search in paths.items()}
            warm = {name: result.ids for name, result in initial.items()}
            scores = {
                name: {a.article_no: a.similarity for a in result.request.law_articles}
                for name, result in initial.items()
            }
            rows.append(dict(question=question, expected=expected, scores=scores, **warm))
            for iteration in range(repeats):
                order = list(paths) if iteration % 2 == 0 else list(reversed(paths))
                for name in order:
                    start = perf_counter_ns()
                    ids = retrieve(paths[name], question).ids
                    elapsed[name].append((perf_counter_ns() - start) / 1e6)
                    if ids != warm[name]:
                        raise AssertionError("unstable ranking")
        tie = {name: retrieve(search, "모델").ids for name, search in paths.items()}
        failures = {}
        for fault in (None, *FAULTS):
            state["fault"] = fault
            query = QUESTIONS[0][0] if fault else "해양 생태계"
            results = {name: retrieve(search, query) for name, search in paths.items()}
            failures[fault or "no_match"] = {
                name: (result.status, result.ids) for name, result in results.items()
            }
    return {
        "rows": rows,
        "top1_equal": sum(bool(r["direct"]) and r["direct"][:1] == r["chain"][:1] for r in rows),
        "ordered_equal": sum(bool(r["direct"]) and r["direct"] == r["chain"] for r in rows),
        "same_set": sum(bool(r["direct"]) and set(r["direct"]) == set(r["chain"]) for r in rows),
        "stable_equal": sum(bool(r["direct"]) and
                            stable(r["scores"]["direct"]) == stable(r["scores"]["chain"])
                            for r in rows),
        "top1_correct": {name: sum(r[name][:1] == (r["expected"],) for r in rows) for name in paths},
        "median_ms": {name: round(statistics.median(ts), 4) for name, ts in elapsed.items()},
        "runs_per_path": repeats * len(rows),
        "tie": tie,
        "failures": failures,
    }


def stable(scores):
    """측정 후 기존 후보 안에서만 점수와 ID로 순서를 맞춰 봄."""
    return sorted(scores, key=lambda key: (-round(scores[key], 6), key))


if __name__ == "__main__":
    print(json.dumps(compare(), ensure_ascii=False, indent=2))
