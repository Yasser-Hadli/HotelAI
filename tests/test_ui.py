from datetime import date
from unittest.mock import Mock

import pytest
import requests
from streamlit.testing.v1 import AppTest

from hotelai.prepare_data import FIELDS


@pytest.fixture
def screen(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-only")
    monkeypatch.setenv("API_URL", "http://test")
    send = Mock()
    monkeypatch.setattr(requests, "post", send)
    page = AppTest.from_file("ui/app.py", default_timeout=15).run()
    assert not page.exception
    assert [t.label for t in page.tabs] == ["Prédiction d’annulation", "Assistant hôtelier"]
    return page, send


def test_form(screen):
    page, send = screen
    send.return_value.status_code = 200
    send.return_value.json.return_value = {"is_canceled": 1}
    page.date_input[0].set_value(date(2027, 3, 1))
    page.checkbox[0].check()
    page.button[0].click().run()
    assert not page.exception and page.warning
    assert send.call_args.args == ("http://test/predict",)
    params = send.call_args.kwargs
    assert params["headers"]["X-API-Key"] == "test-only" and params["timeout"][1] > 0
    payload = params["json"]
    assert tuple(payload) == tuple(FIELDS)
    assert payload["children"] is None and payload["arrival_date"] == "2027-03-01"


@pytest.mark.parametrize("abstained", [True, False])
def test_sources(screen, abstained):
    page, send = screen
    source = dict(id="s1", title="Guide", excerpt="Extrait exact.", source="doc.md")
    send.return_value.status_code = 200
    send.return_value.json.return_value = dict(answer="Exemple", abstained=abstained,
                                              sources=[] if abstained else [source])
    page.text_area[0].input(" Test ? ")
    page.button[1].click().run()
    assert not page.exception and send.call_args.kwargs["json"] == {"question": "Test ?"}
    if abstained:
        assert page.info and not page.expander
    else:
        assert page.expander[0].label == "Guide · s1"
        assert page.text[1].value == "Extrait exact."


@pytest.mark.parametrize("failure", [503, requests.Timeout(), requests.ConnectionError()])
def test_backend_error(screen, failure):
    page, send = screen
    if isinstance(failure, Exception):
        send.side_effect = failure
    else:
        send.return_value.status_code = failure
    page.button[0].click().run()
    assert page.error and not page.exception and not page.subheader
