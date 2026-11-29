import logging
import threading
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.extractor import Extractor
from src.validation import check_prediction

log = logging.getLogger("service")
state: dict = {}
lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["extractor"] = Extractor()
    yield
    state.clear()


app = FastAPI(title="Support message extractor", lifespan=lifespan)


class ExtractRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


class ExtractResponse(BaseModel):
    status: Literal["ok", "unknown"]
    category: str | None = None
    intent: str | None = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/extract", response_model=ExtractResponse)
def extract(request: ExtractRequest) -> dict:
    with lock:
        raw = state["extractor"].predict(request.text)
    result = check_prediction(raw)
    log.info("extract status=%s", result["status"])
    return result