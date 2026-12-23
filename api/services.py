"""Chaque service possède son verrou et réutilise le cache de son module."""
from functools import cache
from threading import Lock

from finetuning import predict as v2

_prediction_lock = Lock()
_rag_lock = Lock()


def predict(booking: dict) -> dict:
    with _prediction_lock:
        return v2.predict(booking)


@cache
def _load_answer():
    # Import tardif pour garder /predict disponible sans le module de Mohammed.
    from rag.answer import answer
    return answer


def ask(question: str) -> dict:
    with _rag_lock:
        return _load_answer()(question)
