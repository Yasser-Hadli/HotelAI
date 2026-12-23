"""Client HTTP minimal pour Ollama (bibliothèque standard uniquement)."""
import json
import urllib.request

from rag import config


def _post(path: str, payload: dict) -> dict:
    request = urllib.request.Request(
        config.OLLAMA_URL + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=config.TIMEOUT) as response:
        return json.load(response)


def embed(texts: list[str]) -> list[list[float]]:
    result = _post("/api/embed", {"model": config.EMBED_MODEL, "input": texts})
    vectors = result.get("embeddings")
    if not vectors or len(vectors) != len(texts):
        raise ConnectionError("Réponse d'embedding Ollama invalide.")
    return vectors


def chat(system: str, user: str) -> str:
    result = _post("/api/chat", {
        "model": config.OLLAMA_MODEL, "stream": False, "format": "json",
        "options": {"temperature": 0},
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}]})
    return result["message"]["content"]
