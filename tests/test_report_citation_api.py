"""Exercise the real HTTP response model in the default pytest testpaths."""
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.chat import chat as route
from app.schemas.chat.chat import ChatAnswerResponse
from app.services.chat.chat import generate_chat_answer
from test_audit_next_section_identity import TrialResponse, examples, score, trial


def test_section_identity_at_http_boundary():
    app = FastAPI()
    app.include_router(route.router)
    observed = []
    with TestClient(app) as client:
        for example in examples():
            def answer(request, case=example):
                assert request == case.request
                response = generate_chat_answer(request, complete_fn=lambda *_a, **_k: case.raw_answer)
                observed.append(response)
                return response

            with patch.object(route, "generate_chat_answer", side_effect=answer) as generate:
                result = client.post("/internal/v1/chat/answers", json=example.request.model_dump(mode="json"))
            generate.assert_called_once()
            assert result.status_code == 200
            assert result.json() == observed[-1].model_dump(mode="json")
            response = ChatAnswerResponse.model_validate(result.json())
            metrics = score(example, response)
            assert metrics["collisions"] == int(example.family == "same_title")
            assert metrics["repeats"] == int(example.family == "repeat")
            assert metrics["recovered"] == (0 if example.family == "same_title" else len(example.expected))

            # The comparison schema is local. It does not replace the route's response model.
            candidate = trial(example.request, example.raw_answer, response)
            decoded = TrialResponse.model_validate_json(candidate.model_dump_json())
            assert score(example, decoded)["exact"] == 1
    assert len(observed) == 24
