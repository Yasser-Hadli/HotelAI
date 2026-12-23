"""Contrat de l'import RAG et passage API → interface, sans modèle ni réseau."""
import logging
import sys
from types import ModuleType

import pytest
import requests
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api import services
from api.main import app

SOURCE = {"id": "demo#01", "title": "Guide", "source": "rag/corpus/demo.md", "excerpt": "Extrait exact."}
AUTH = {"X-API-Key": "test-only"}
BOOKING = {"hotel": "City Hotel", "arrival_date": "2017-07-15", "lead_time": 30,
           "stays_in_weekend_nights": 1, "stays_in_week_nights": 2, "adults": 2,
           "children": None, "babies": 0, "meal": "BB", "market_segment": "Online TA",
           "distribution_channel": "TA/TO", "reserved_room_type": "A"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-only")
    services._load_answer.cache_clear()
    with TestClient(app) as http:
        yield http
    services._load_answer.cache_clear()


def install_answer(monkeypatch, result):
    module = ModuleType("rag.answer")
    module.answer = lambda question: result
    monkeypatch.setitem(sys.modules, "rag.answer", module)


def test_prediction_independent_when_rag_absent(client, monkeypatch):
    # Isoler explicitement l'absence, y compris si un autre développeur a rag/answer.py.
    monkeypatch.setitem(sys.modules, "rag.answer", None)
    monkeypatch.setattr(services.v2, "predict", lambda booking: {"is_canceled": 0})
    assert client.post("/ask", headers=AUTH, json={"question": "Bonjour"}).status_code == 503
    assert client.post("/predict", headers=AUTH, json=BOOKING).json() == {"is_canceled": 0}


@pytest.mark.parametrize("result,status", [
    ({"answer": "Réponse", "sources": [SOURCE], "abstained": False}, 200),
    ({"answer": "Information insuffisante", "sources": [], "abstained": True}, 200),
    ({"answer": "Réponse", "sources": [], "abstained": False}, 502),
    ({"answer": "Réponse", "sources": [SOURCE], "abstained": True}, 502),
    ({"answer": "Réponse", "sources": [{"id": "s1"}], "abstained": False}, 502),
])
def test_imported_answer_contract(client, monkeypatch, result, status):
    install_answer(monkeypatch, result)
    response = client.post("/ask", headers=AUTH, json={"question": " Question ? "})
    assert response.status_code == status
    if status == 200:
        assert response.json() == result


def test_import_cache_can_be_cleared(client, monkeypatch):
    first = {"answer": "Premier", "sources": [], "abstained": True}
    second = {"answer": "Second", "sources": [], "abstained": True}
    install_answer(monkeypatch, first)
    assert client.post("/ask", headers=AUTH, json={"question": "Q"}).json() == first
    install_answer(monkeypatch, second)
    assert client.post("/ask", headers=AUTH, json={"question": "Q"}).json() == first
    services._load_answer.cache_clear()
    assert client.post("/ask", headers=AUTH, json={"question": "Q"}).json() == second


def test_ui_receives_validated_answer(client, monkeypatch):
    result = {"answer": "Réponse", "sources": [SOURCE], "abstained": False}
    install_answer(monkeypatch, result)
    monkeypatch.setenv("API_URL", "http://test")
    monkeypatch.setattr(requests, "post", lambda url, json, headers, **kwargs:
                        client.post("/ask", json=json, headers=headers))
    page = AppTest.from_file("ui/app.py", default_timeout=30).run()
    page.text_area[0].input("Question ?")
    page.button[1].click().run()
    assert not page.exception and not page.error
    assert page.expander[0].label == "Guide · demo#01"
    assert [text.value for text in page.text] == ["Réponse", "Extrait exact.", "rag/corpus/demo.md"]


def test_unexpected_failure_is_logged_without_exception_details(client, monkeypatch, caplog):
    def fail(_):
        raise RuntimeError("sensitive-message")
    monkeypatch.setattr(services, "ask", fail)
    with caplog.at_level(logging.ERROR, logger="api.main"):
        response = client.post("/ask", headers=AUTH, json={"question": "Q"})
    assert response.status_code == 503
    assert "Erreur inattendue" in caplog.text
    assert "sensitive-message" not in caplog.text + response.text
