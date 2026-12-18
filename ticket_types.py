from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TicketDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    service_id: Literal["upload", "auth", "search"]
    subject: str = Field(min_length=1, max_length=150)
    description: str = Field(min_length=1, max_length=2000)
