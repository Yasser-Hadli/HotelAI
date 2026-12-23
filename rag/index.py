"""Lecture du corpus et découpage en passages par section."""
import re
from pathlib import Path

from rag import config

MAX_WORDS = 300


def parse(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    match = re.match(r"---\n(.*?)\n---\n(.*)", text, re.S)
    if not match:
        raise ValueError(f"En-tête manquant : {path.name}")
    meta = dict(line.split(": ", 1) for line in match.group(1).splitlines())
    if meta.get("id") != path.stem:
        raise ValueError(f"Identifiant différent du nom de fichier : {path.name}")
    return {**meta, "file": path.name, "body": match.group(2)}


def chunk(doc: dict) -> list[dict]:
    passages = []
    for number, section in enumerate(re.split(r"^## ", doc["body"], flags=re.M)[1:], 1):
        heading, _, content = section.partition("\n")
        content = " ".join(content.split())
        words = content.split()
        if len(words) > MAX_WORDS:
            raise ValueError(f"Section trop longue : {doc['id']} / {heading}")
        passages.append({"id": f"{doc['id']}#{number:02d}", "doc": doc["id"],
                         "title": f"{doc['title']} — {heading.strip()}",
                         "source": doc["file"], "version": doc["version"],
                         "text": content})
    return passages


def load_passages(corpus_dir: Path = config.CORPUS_DIR) -> list[dict]:
    docs = [parse(p) for p in sorted(corpus_dir.glob("*.md")) if p.name != "LICENCE.md"]
    return [passage for doc in docs for passage in chunk(doc)]


def embedding_text(passage: dict) -> str:
    return f"{passage['title']}\n{passage['text']}"
