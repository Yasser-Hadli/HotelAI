"""Recherche des passages les plus proches par similarité cosinus."""
import json
import math
from functools import cache

from rag import config, ollama


class IndexUnavailableError(RuntimeError):
    pass


@cache
def load_index(path=config.INDEX_PATH) -> tuple:
    if not path.exists():
        raise IndexUnavailableError("Index absent : lancer python -m rag.build_index")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["embed_model"] != config.EMBED_MODEL:
        raise IndexUnavailableError("Index construit avec un autre modèle d'embedding.")
    return tuple(data["passages"])


def cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def search(question: str, passages=None, k: int = config.TOP_K,
           instruction: bool = True, embed=None) -> list[dict]:
    passages = load_index() if passages is None else passages
    embed = embed or ollama.embed
    query = (config.QUERY_INSTRUCTION if instruction else "") + question
    vector = embed([query])[0]
    scored = [{**p, "score": cosine(vector, p["vector"])} for p in passages]
    return sorted(scored, key=lambda p: p["score"], reverse=True)[:k]
