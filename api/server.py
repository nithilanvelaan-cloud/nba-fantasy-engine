"""The local, read-only server behind the Chrome side panel.

    .venv/bin/python -m api.server

SAFETY RULES
- Listens on 127.0.0.1 only, so nothing outside this computer can reach it.
- Never writes to Sleeper, ESPN or Yahoo. The adapters can only read.
- ESPN cookies arrive in a POST body, stay in memory, and are never printed,
  logged or saved. (Uvicorn's access log shows only the address, never the body.)
- Web pages are refused: only a Chrome extension (or a local tool) may ask.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from typing import Literal

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, SecretStr
from starlette.middleware.trustedhost import TrustedHostMiddleware

from api import leagues
from api.report import _shots, build_report
from src import sync_daily
from src.adapters.demo_adapter import load_demo_league

HOST, PORT = "127.0.0.1", 8765
EXTENSION_ORIGIN = r"^chrome-extension://[a-z]{32}$"
CACHE_SECONDS = 150        # how long an answer is reused when you switch tabs
STALE_SECONDS = 6 * 3600   # how old a saved answer may be if the site is down
CACHE_SIZE = 20

_cache: dict[str, tuple[float, dict]] = {}  # in memory only
_lock = threading.Lock()


class PlanRequest(BaseModel):
    url: str | None = Field(None, max_length=2000)
    team_id: str | None = Field(None, max_length=30)  # picked from the list
    espn_s2: SecretStr | None = None
    swid: SecretStr | None = None
    demo_scoring: Literal["points", "h2h_categories"] = "points"
    refresh: bool = False


def _secret(value: SecretStr | None) -> str | None:
    return value.get_secret_value().strip() or None if value else None


def _key(*parts) -> str:
    """A fingerprint of the request, so one sign-in never sees another's answer."""
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def _cached(key: str, max_age: float) -> dict | None:
    with _lock:
        saved = _cache.get(key)
    if saved is None or time.monotonic() - saved[0] > max_age:
        return None
    age = int(time.monotonic() - saved[0])
    return {**saved[1], "cached": True, "age_seconds": age}


def _remember(key: str, answer: dict) -> dict:
    with _lock:
        _cache[key] = (time.monotonic(), answer)
        while len(_cache) > CACHE_SIZE:
            _cache.pop(min(_cache, key=lambda k: _cache[k][0]))
    return {**answer, "cached": False, "age_seconds": 0}


def _demo(scoring: str) -> dict:
    report = build_report(load_demo_league(scoring))
    return {"status": "ok", "demo": True, "banner": "", "detected": None, **report}


def _diagnostic(found: dict, result, s2: str | None, swid: str | None) -> str:
    """What went wrong, using only yes/no and a status number. Never a cookie value."""
    if found["platform"] != "espn":
        return ""
    status = result.data.get("http_status") if isinstance(result.data, dict) else None
    return (f"espn_s2 found: {'yes' if s2 else 'no'}, SWID found: {'yes' if swid else 'no'}, "
            f"ESPN HTTP status: {status or 'no reply'}")


def plan_for(request: PlanRequest) -> dict:
    found = leagues.detect(request.url)
    s2, swid = _secret(request.espn_s2), _secret(request.swid)
    if found is None:
        key = _key("demo", request.demo_scoring)
        saved = None if request.refresh else _cached(key, CACHE_SECONDS)
        return saved or _remember(key, _demo(request.demo_scoring))

    if found["platform"] != "espn":
        s2 = swid = None
    key = _key(found, request.team_id, s2, swid)
    if not request.refresh and (saved := _cached(key, CACHE_SECONDS)):
        return saved
    result = leagues.load(found, request.team_id, s2, swid)

    if result.ok:
        answer = {"status": "ok", "demo": False, "detected": found,
                  "banner": result.message, **build_report(result.data)}
        # Old data from an outage shouldn't be reused as if it were fresh.
        return answer | {"cached": False} if result.from_cache else _remember(key, answer)
    if isinstance(result.data, dict) and result.data.get("teams"):
        return {"status": "choose_team", "detected": found, "banner": result.message,
                "teams": [{"id": str(i), "name": str(n)} for i, n in result.data["teams"]]}
    if "private" not in result.message and (saved := _cached(key, STALE_SECONDS)):
        saved["banner"] = (f"{result.message} Showing your league from "
                           f"{saved['age_seconds'] // 60} minute(s) ago.")
        return saved
    # No demo here: made-up advice beside a real roster would mislead.
    message = result.message.replace(", or use Demo Mode", "")
    return {"status": "error", "detected": found, "message": message,
            "diagnostic": _diagnostic(found, result, s2, swid)}


app = FastAPI(title="NBA Co-Manager (read-only)", docs_url=None, redoc_url=None,
              openapi_url=None)


@app.middleware("http")
async def only_extensions(request: Request, call_next):
    """Stop web pages from calling us, even requests that CORS wouldn't block."""
    origin = request.headers.get("origin")
    if origin and not re.fullmatch(EXTENSION_ORIGIN, origin):
        return JSONResponse({"status": "error", "message": "Not allowed."}, status_code=403)
    return await call_next(request)


app.add_middleware(CORSMiddleware, allow_origin_regex=EXTENSION_ORIGIN,
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
# Refuses other host names, which blocks "DNS rebinding" tricks.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


@app.exception_handler(RequestValidationError)
async def bad_request(request: Request, error: RequestValidationError):
    # FastAPI's normal reply repeats what was sent, which could include cookies.
    return JSONResponse({"status": "error", "message": "The side panel sent something the "
                         "server didn't understand. Reload the extension."}, status_code=422)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "app": "nba-co-manager"}


def _forget_answers() -> None:
    """New data arrived, so old answers and saved shot tables are out of date."""
    with _lock:
        _cache.clear()
    _shots.cache_clear()


@app.post("/sync")
def start_sync():
    """Fetch the latest games, injuries and news. It runs in the background."""
    try:
        return sync_daily.start_background(on_done=_forget_answers)
    except Exception as error:
        return JSONResponse({"status": "error", "message": "Couldn't start the sync "
                             f"({type(error).__name__})."}, status_code=500)


@app.get("/sync")
def sync_status():
    try:
        return sync_daily.job_status()
    except Exception as error:
        return JSONResponse({"status": "error", "message": "Couldn't check the sync "
                             f"({type(error).__name__})."}, status_code=500)


@app.post("/plan")
def plan(request: PlanRequest):
    try:
        return plan_for(request)
    except Exception as error:  # last safety net: no traceback, and nothing sent back
        print(f"Plan failed: {type(error).__name__}")
        return JSONResponse({"status": "error", "message": "Couldn't work out your plan "
                             f"({type(error).__name__}). Press Refresh to try again."},
                            status_code=500)


def main() -> None:
    print(f"NBA Co-Manager server (read-only) on http://{HOST}:{PORT}. Press Ctrl+C to stop.")
    uvicorn.run(app, host=HOST, port=PORT)


if __name__ == "__main__":
    main()
