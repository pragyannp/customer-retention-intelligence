"""The model as a web service.   python -m retention_intelligence serve   then open http://127.0.0.1:8000/docs

POST /ask     one customer, and what an offer costs and does  ->  the hazard with its range, and whether a contact pays
GET  /policy  which answers are used, and which are never asked for
GET  /health  is the service awake?

Every answer carries a record of how it came about. Nothing about the customer is stored here.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from . import __version__, features, hazard, pipeline, settings, threshold
from .calibration import logit

log = logging.getLogger("retention_intelligence.api")
KNOWN = {*features.NUMBERS, *features.FLAGS, *features.WORDS}


class Customer(BaseModel):
    """What is known about a customer. Any answer may be missing, and a question that isn't on the list is refused."""

    model_config = ConfigDict(extra="forbid")
    tenure: Annotated[int, Field(ge=1, le=240, examples=[11], description="months since the contract began")]
    handset_age: Annotated[float, Field(ge=0, le=240, examples=[10.9], description="months")]
    bill: Annotated[float, Field(ge=0, le=5000, examples=[62], description="dollars a month")]
    minutes_change: Annotated[float | None, Field(ge=-20000, le=20000, examples=[-120], description="minutes of this month against the three before")] = None
    help_calls: Annotated[float | None, Field(ge=0, le=1000)] = None
    other: dict[str, float | str] = Field(default_factory=dict, description="any other answer that GET /policy lists")
    psi: Annotated[float, Field(gt=0, le=1.5, description="the offer multiplies the hazard by this")] = settings.HOPE
    cost: Annotated[float, Field(ge=0, le=1000, description="dollars for one contact")] = settings.CONTACT


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model, app.state.level = pipeline.load(), pipeline.load("level")
    app.state.fingerprint = hashlib.sha256((settings.ARTIFACTS / "model.pkl").read_bytes()).hexdigest()[:16]
    yield


app = FastAPI(title="Customer retention intelligence", version=__version__, lifespan=lifespan, description="Who is about to leave, and who would stay if asked?")


@app.middleware("http")
async def write_down(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    log.info("%s %s -> %s in %.0f ms", request.method, request.url.path, response.status_code, 1000 * (time.perf_counter() - started))
    return response


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/policy")
def policy() -> dict:
    return {"questions": features.GROUPS, "yes or no": features.FLAGS, "words": features.WORDS, "never asked": features.NEVER}


def row(c: Customer) -> pd.DataFrame:
    """One customer in the words of the model. Whatever isn't known stays unknown, and the ratios follow from what is known."""
    if named := [k for k in c.other if k in features.NEVER]:
        raise HTTPException(422, f"Nobody should get or miss an offer because of {', '.join(named)}.")
    if unknown := set(c.other) - KNOWN:
        raise HTTPException(422, f"There is no question called {sorted(unknown)}. GET /policy lists them.")
    v: dict = dict.fromkeys(features.NUMBERS, np.nan) | dict.fromkeys(features.FLAGS, 0) | dict.fromkeys(features.WORDS, "none")
    v |= {
        "tenure": c.tenure,
        "contract_age": float(np.log(c.tenure)),
        "handset_age": c.handset_age,
        "bill": c.bill,
        "handset_share": min(c.handset_age / c.tenure, 1.2),
        "months_before_handset": max(c.tenure - c.handset_age, 0),
    }
    v |= {k: x for k, x in {"minutes_change": c.minutes_change, "help_calls": c.help_calls}.items() if x is not None}
    return pd.DataFrame([v | c.other])


@app.post("/ask")
def ask(c: Customer, request: Request) -> dict:
    model, level = request.app.state.model, request.app.state.level
    x = model[:-1].transform(features.table(row(c))).astype(np.float32)
    eta, doubt, log_r = float(model[-1].eta(x)[0]), float(model[-1].doubt(x)[0]), model[-1].log_r_

    def chance(e: float) -> float:
        z = level["slope"] * logit(hazard.link(np.array([e]), log_r)[0]) + level["level"] - log_r
        return float(1 / (1 + np.exp(-z[0])))

    p = chance(eta)
    earns = float(threshold.worth(np.array([p]), np.array([c.bill]), c.psi, c.cost)[0])
    border = float(threshold.border(np.array([c.bill]), c.psi, c.cost)[0])
    return {
        "leaves next month": round(p, 4),
        "nine times in ten between": [round(chance(eta - 1.645 * doubt), 4), round(chance(eta + 1.645 * doubt), 4)],
        "still there after a year, if nothing changes": round((1 - p) ** 12, 3),
        "a contact earns, in dollars": round(earns, 2),
        "ask": earns > 0,
        "a contact pays from a chance of": None if np.isnan(border) else round(border, 4),
        "record": {
            "version": __version__,
            "model": request.app.state.fingerprint,
            "input": hashlib.sha256(json.dumps(c.model_dump(), sort_keys=True).encode()).hexdigest()[:16],
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    }
