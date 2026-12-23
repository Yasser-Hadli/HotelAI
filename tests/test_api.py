import pytest
from fastapi.testclient import TestClient

from api import services
from api.main import app
from api.schemas import Booking
from finetuning.predict import InvalidModelResponseError, ModelUnavailableError
from hotelai.prepare_data import FIELDS, INTEGER_FIELDS

BOOKING = dict(hotel="City Hotel", arrival_date="2017-07-15", lead_time=30,
               stays_in_weekend_nights=1, stays_in_week_nights=2, adults=2,
               children=None, babies=0, meal="BB", market_segment="Online TA",
               distribution_channel="TA/TO", reserved_room_type="A")
QUESTION = {"question": "Que signifie is_canceled ?"}
SOURCE = dict(id="demo#01", title="Démo", source="demo.md", excerpt="Extrait exact.")
AUTH = {"X-API-Key": "test-only"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-only")
    with TestClient(app) as http:
        yield http


def test_missing_config(monkeypatch):
    monkeypatch.setenv("API_KEY", " ")
    with pytest.raises(RuntimeError, match="API_KEY"), TestClient(app):
        pass


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize("path,body", [("/predict", BOOKING), ("/ask", QUESTION)])
@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "bad"}])
def test_auth(client, path, body, headers):
    assert client.post(path, json=body, headers=headers).status_code == 401


def test_prediction(client, monkeypatch):
    assert tuple(Booking.model_fields) == tuple(FIELDS)
    assert {k for k, v in BOOKING.items() if type(v) is int or v is None} == INTEGER_FIELDS
    calls = []
    monkeypatch.setattr(services, "predict", lambda b: calls.append(b) or {"is_canceled": 0})
    response = client.post("/predict", headers=AUTH, json=BOOKING)
    assert response.status_code == 200 and response.json() == {"is_canceled": 0}
    assert calls == [BOOKING]


@pytest.mark.parametrize("change", [{"adults": -1}, {"children": True}, {"adults": "2"},
                                    {"arrival_date": "2025-02-29"}, {"arrival_date": "20250101"},
                                    {"meal": " "}, {"is_canceled": 0}, None])
def test_invalid_booking(client, change, monkeypatch):
    monkeypatch.setattr(services, "predict", lambda _: pytest.fail("appel inattendu"))
    body = BOOKING | (change or {})
    if change is None:
        del body["children"]
    response = client.post("/predict", json=body, headers=AUTH)
    assert response.status_code == 422 and "City Hotel" not in response.text


@pytest.mark.parametrize("question", ["", "  ", "a" * 501, 12])
def test_invalid_question(client, question, monkeypatch):
    monkeypatch.setattr(services, "ask", lambda _: pytest.fail("appel inattendu"))
    assert client.post("/ask", json={"question": question}, headers=AUTH).status_code == 422


@pytest.mark.parametrize("abstained", [True, False])
def test_answer(client, monkeypatch, abstained):
    result = dict(answer="Exemple", sources=[] if abstained else [SOURCE], abstained=abstained)
    monkeypatch.setattr(services, "ask", lambda q: result)
    response = client.post("/ask", json=QUESTION, headers=AUTH)
    assert response.status_code == 200 and response.json() == result


@pytest.mark.parametrize("service,result,status", [
    ("predict", ModelUnavailableError("secret"), 503),
    ("predict", InvalidModelResponseError("secret"), 502),
    ("predict", {"is_canceled": True}, 502),
    ("predict", {"is_canceled": 2}, 502),
    ("ask", ConnectionError("secret"), 503),
    ("ask", dict(answer="Réponse", sources=[], abstained=False), 502),
    ("ask", dict(answer="Réponse", sources=[SOURCE], abstained=True), 502),
])
def test_service_failure(client, monkeypatch, service, result, status):
    def fake(_):
        if isinstance(result, Exception):
            raise result
        return result
    monkeypatch.setattr(services, service, fake)
    body = QUESTION if service == "ask" else BOOKING
    response = client.post("/" + service, json=body, headers=AUTH)
    assert response.status_code == status and "secret" not in response.text
