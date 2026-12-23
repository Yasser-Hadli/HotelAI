"""Interface locale. Seul le serveur Streamlit envoie la clé à FastAPI."""
import json
import os
from datetime import date
from pathlib import Path
from time import monotonic

import requests
import streamlit as st
from dotenv import load_dotenv

from hotelai.prepare_data import FIELDS, INTEGER_FIELDS

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
LABELS = {
    "hotel": "Hôtel", "arrival_date": "Date d’arrivée",
    "lead_time": "Délai avant l’arrivée (jours)",
    "stays_in_weekend_nights": "Nuits le week-end",
    "stays_in_week_nights": "Nuits en semaine",
    "adults": "Adultes", "children": "Enfants", "babies": "Bébés",
    "meal": "Repas", "market_segment": "Segment de clientèle",
    "distribution_channel": "Canal de distribution",
    "reserved_room_type": "Chambre réservée",
}
DEFAULTS = {"lead_time": 30, "adults": 2, "stays_in_weekend_nights": 1,
            "stays_in_week_nights": 2}
ERRORS = {401: "Clé API absente ou incorrecte.",
          422: "Vérifiez les champs saisis.",
          502: "Le modèle a produit une réponse invalide.",
          503: "Service indisponible. Vérifiez le modèle ou l’index documentaire."}


@st.cache_data
def categories():
    values = {k: set() for k in FIELDS if k not in INTEGER_FIELDS and k != "arrival_date"}
    with (ROOT / "data/prepared/train.jsonl").open(encoding="utf-8") as rows:
        for line in rows:
            prompt = json.loads(line)["messages"][1]["content"]
            booking = json.loads(prompt.removeprefix("Réservation : "))
            for key in values:
                values[key].add(booking[key])
    return {k: sorted(v) for k, v in values.items()}


def booking_payload(values, unknown_children):
    payload = {key: values[key] for key in FIELDS}
    payload["arrival_date"] = values["arrival_date"].isoformat()
    if unknown_children:
        payload["children"] = None
    return payload


def post(route, payload):
    base = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
    start = monotonic()
    try:
        with st.spinner("Traitement en cours…"):
            response = requests.post(
                base + route, json=payload,
                headers={"X-API-Key": os.getenv("API_KEY", "").strip()},
                timeout=(5, float(os.getenv("API_TIMEOUT", "180"))),
                allow_redirects=False,
            )
        if response.status_code != 200:
            st.error(ERRORS.get(response.status_code, "Erreur de communication avec l’API."))
            return None
        return response.json()
    except requests.Timeout:
        st.error("Délai dépassé. Le premier chargement du modèle peut prendre plusieurs minutes.")
    except requests.RequestException:
        st.error("API inaccessible ou réponse illisible.")
    except ValueError:
        st.error("Vérifiez le délai API_TIMEOUT.")
    finally:
        st.caption(f"Temps de réponse · {monotonic() - start:.1f} s")


def reservation():
    options = categories()
    with st.form("booking"):
        cols = st.columns(3)
        values = {}
        for i, key in enumerate(FIELDS):
            with cols[i % 3]:
                if key in INTEGER_FIELDS:
                    values[key] = st.number_input(LABELS[key], min_value=0,
                                                  value=DEFAULTS.get(key, 0), step=1)
                elif key == "arrival_date":
                    values[key] = st.date_input(LABELS[key], date.today(), format="DD/MM/YYYY")
                else:
                    values[key] = st.selectbox(LABELS[key], options[key])
        unknown = st.checkbox("Nombre d’enfants inconnu (ignorer la valeur saisie)")
        submit = st.form_submit_button("Prédire l’annulation", type="primary")
    if submit:
        result = post("/predict", booking_payload(values, unknown))
        if result is not None:
            label = result["is_canceled"]
            st.subheader("1 · Annulation ou absence prévue" if label else "0 · Séjour prévu")
            st.warning("Des fausses alertes sont possibles. Vérifiez la réservation avant toute décision.")


def assistant():
    with st.form("assistant"):
        question = st.text_area("Question sur les documents hôteliers", max_chars=500,
                                placeholder="Que signifie is_canceled ?")
        submit = st.form_submit_button("Interroger les documents", type="primary")
    if not submit:
        return
    if not question.strip():
        st.warning("Saisissez une question.")
        return
    result = post("/ask", {"question": question.strip()})
    if result is None:
        return
    if result["abstained"]:
        st.info("Information insuffisante dans les documents.")
    st.text(result["answer"])
    for source in result["sources"]:
        with st.expander(f'{source["title"]} · {source["id"]}', expanded=True):
            st.text(source["excerpt"])
            st.text(source["source"])


if __name__ == "__main__":
    st.set_page_config(page_title="HotelAI", layout="centered")
    st.title("HotelAI")
    booking_tab, assistant_tab = st.tabs(["Prédiction d’annulation", "Assistant hôtelier"])
    with booking_tab:
        reservation()
    with assistant_tab:
        assistant()
