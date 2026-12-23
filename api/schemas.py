"""Contrats HTTP de HotelAI."""
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from finetuning.data import booking_prompt


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


Count = Annotated[int, Field(ge=0)]
Text = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]


class Booking(Contract):
    hotel: Text
    arrival_date: str
    lead_time: Count
    stays_in_weekend_nights: Count
    stays_in_week_nights: Count
    adults: Count
    children: Count | None
    babies: Count
    meal: Text
    market_segment: Text
    distribution_channel: Text
    reserved_room_type: Text

    @model_validator(mode="after")
    def validate_booking(self):
        # Réutilise FIELDS, INTEGER_FIELDS et la validation ISO du modèle V2.
        booking_prompt(self.model_dump())
        return self


class Question(Contract):
    question: str = Field(min_length=1, max_length=500, pattern=r"\S")


class Prediction(Contract):
    is_canceled: int = Field(ge=0, le=1)


class Source(Contract):
    id: Text
    title: Text
    source: Text
    excerpt: Text


class Answer(Contract):
    answer: Text
    sources: list[Source]
    abstained: bool

    @model_validator(mode="after")
    def check_sources(self):
        if self.abstained == bool(self.sources):
            raise ValueError("Sources incompatibles avec la réponse.")
        return self
