import logging
import os
from contextlib import asynccontextmanager
from secrets import compare_digest

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import ValidationError

from api import services
from api.schemas import Answer, Booking, Prediction, Question
from finetuning.predict import InvalidModelResponseError, ModelUnavailableError

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()
    key = os.getenv("API_KEY", "").strip()
    if not key:
        raise RuntimeError("API_KEY doit être définie avant le démarrage.")
    app.state.api_key = key.encode()
    yield


app = FastAPI(title="HotelAI", version="1.0.0", lifespan=lifespan)
header = APIKeyHeader(name="X-API-Key", auto_error=False)


def authenticate(request: Request, key: str | None = Security(header)):
    if not key or not compare_digest(key.encode(), request.app.state.api_key):
        raise HTTPException(401, "Clé API absente ou incorrecte.")


@app.exception_handler(RequestValidationError)
async def invalid_input(request: Request, exc: RequestValidationError):
    # Ne jamais renvoyer la réservation dans une erreur de validation.
    errors = [{"loc": e["loc"], "type": e["type"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/health")
def health():
    return {"status": "ok"}


def invoke(service, payload, schema, unavailable):
    try:
        result = service(payload)
    except InvalidModelResponseError:
        logger.warning("Réponse invalide : %s", schema.__name__)
        raise HTTPException(502, "Réponse du modèle invalide.") from None
    except (ModelUnavailableError, ImportError, OSError):
        logger.warning("Service indisponible : %s", schema.__name__)
        raise HTTPException(503, unavailable) from None
    except Exception:
        # Les messages et traces d'exceptions peuvent contenir des secrets ou des données.
        logger.error("Erreur inattendue du service : %s", schema.__name__)
        raise HTTPException(503, unavailable) from None
    try:
        return schema.model_validate(result)
    except ValidationError:
        logger.warning("Réponse non conforme : %s", schema.__name__)
        raise HTTPException(502, "Réponse du modèle invalide.") from None


@app.post("/predict", dependencies=[Depends(authenticate)])
def predict(booking: Booking) -> Prediction:
    return invoke(services.predict, booking.model_dump(), Prediction,
                  "Modèle V2 indisponible. Vérifiez les poids et l’adaptateur.")


@app.post("/ask", dependencies=[Depends(authenticate)])
def ask(query: Question) -> Answer:
    return invoke(services.ask, query.question.strip(), Answer,
                  "Assistant indisponible. Vérifiez le module RAG, l’index et le modèle Ollama.")
