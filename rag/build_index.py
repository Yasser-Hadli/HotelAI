"""Construit l'index local : python -m rag.build_index"""
import json

from rag import config, ollama
from rag.index import embedding_text, load_passages


def build(path=config.INDEX_PATH) -> int:
    passages = load_passages()
    vectors = ollama.embed([embedding_text(p) for p in passages])
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"embed_model": config.EMBED_MODEL,
            "passages": [{**p, "vector": v} for p, v in zip(passages, vectors)]}
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return len(passages)


if __name__ == "__main__":
    print(f"{build()} passages indexés dans {config.INDEX_PATH}")
