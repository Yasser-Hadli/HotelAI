"""Évaluation : python -m rag.evaluate [--answers]

Compare deux configurations de recherche (requête avec ou sans instruction) par hit@1
et hit@3, puis, avec --answers, mesure l'abstention et la validité des citations.
"""
import json
import sys

from rag import answer, config, retrieve

QUESTIONS = config.ROOT / "questions.jsonl"


def load_questions():
    return [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line]


def retrieval(questions, instruction: bool) -> dict:
    answerable = [q for q in questions if q["expected"]]
    hit1 = hit3 = 0
    for q in answerable:
        ids = [p["id"] for p in retrieve.search(q["question"], instruction=instruction)]
        hit1 += ids[0] in q["expected"]
        hit3 += any(i in q["expected"] for i in ids)
    n = len(answerable)
    return {"instruction": instruction, "questions": n,
            "hit@1": round(hit1 / n, 3), "hit@3": round(hit3 / n, 3)}


def scores(questions) -> list:
    return [{"id": q["id"], "answerable": bool(q["expected"]),
             "top_score": round(retrieve.search(q["question"])[0]["score"], 3)}
            for q in questions]


def answers(questions) -> dict:
    rows, correct = [], 0
    for q in questions:
        result = answer.answer(q["question"])
        ok = result["abstained"] != bool(q["expected"])
        if ok and not result["abstained"]:
            ok = any(s["id"] in q["expected"] for s in result["sources"])
        correct += ok
        rows.append({"id": q["id"], "ok": ok, **result})
    return {"correct": correct, "total": len(questions), "details": rows}


if __name__ == "__main__":
    qs = load_questions()
    report = {"retrieval": [retrieval(qs, True), retrieval(qs, False)],
              "scores": scores(qs), "min_score": config.MIN_SCORE}
    if "--answers" in sys.argv:
        report["answers"] = answers(qs)
    print(json.dumps(report, ensure_ascii=False, indent=1))
