import json
import os
from pathlib import Path
from secrets import compare_digest

from fastapi import HTTPException
from fastapi.security import HTTPBearer


STATE_PATH = Path(__file__).resolve().parent / "data" / "service_state.json"
bearer = HTTPBearer()


def read_state():
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def find_identity(state, token):
    for identity in state["identities"]:
        user_id = identity["user_id"].upper()
        expected_token = os.getenv(f"NIMBUSDESK_TOKEN_{user_id}")
        if expected_token and compare_digest(token.encode(), expected_token.encode()):
            return identity

    raise HTTPException(401, "Invalid NimbusDesk token", headers={"WWW-Authenticate": "Bearer"})
