"""Paramètres du module RAG, surchargeables par variables d'environnement."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "corpus"
INDEX_PATH = ROOT / "index" / "index.json"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "qwen3-embedding:0.6b")
TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "120"))

TOP_K = 3
# Score cosinus minimal du meilleur passage ; en dessous, abstention.
MIN_SCORE = float(os.getenv("RAG_MIN_SCORE", "0.6"))
QUERY_INSTRUCTION = ("Instruct: Retrouver la procédure hôtelière qui répond à la question\n"
                     "Query: ")
ABSTENTION = "Je ne trouve pas la réponse dans les documents."
