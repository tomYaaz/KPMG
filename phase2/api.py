"""Stateless FastAPI service. Run: uvicorn phase2.api:app --port 8000"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from phase2.catalog import load_catalog
from phase2.handler import handle_chat
from phase2.ops_log import activity, alert_label, metrics_text, snapshot
from phase2.vectors import load_catalog_vectors

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "local_stats" / "phase2.log"
INTERACTION_PATH = ROOT / "local_stats" / "phase2-interactions.log"
VECTOR_PATH = ROOT / "local_stats" / "phase2-vectors.json"
CATALOG = load_catalog()
SENTENCES = {record.sentence() for record in CATALOG.records}
VECTORS = load_catalog_vectors(VECTOR_PATH, SENTENCES)

app = FastAPI(title="Health fund benefits")


class ChatBody(BaseModel):
    phase: str = "collect"
    language: str = "en"
    confirmed: bool = False
    profile: dict = Field(default_factory=dict)
    history: list = Field(default_factory=list)
    message: str = ""
    pendingQuestion: str = ""
    detailsSet: bool = False
    qaStart: int = 0


@app.get("/health")
def health() -> dict:
    counts = snapshot(LOG_PATH)
    return {
        "benefitCells": len(CATALOG.benefits),
        "requests": counts["requests"],
        "refusals": counts["refusals"],
        "fallbacks": counts["fallbacks"],
        "errors": counts["errors"],
        "alert": alert_label(counts),
    }


@app.get("/stats", response_class=HTMLResponse)
def stats() -> HTMLResponse:
    """Read-only view of the operational counters. The chat page does not show this."""
    return HTMLResponse(_stats_page(activity(LOG_PATH), len(CATALOG.benefits)))


@app.get("/metrics")
def metrics() -> PlainTextResponse:
    """Prometheus text for the same counters. No profile and no dialogue."""
    return PlainTextResponse(
        metrics_text(LOG_PATH, cells=len(CATALOG.benefits)),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.post("/v1/chat")
async def chat(body: ChatBody) -> dict:
    result = await handle_chat(body.model_dump(), **_dependencies())
    return result.as_dict()


@app.post("/v1/chat/stream")
async def chat_stream(body: ChatBody) -> StreamingResponse:
    """One stage event per model step, then the same JSON body as POST /v1/chat."""
    queue: asyncio.Queue = asyncio.Queue()

    async def progress(stage: str) -> None:
        await queue.put({"type": "progress", "stage": stage})

    async def run() -> None:
        try:
            result = await handle_chat(body.model_dump(), **_dependencies(progress))
            await queue.put({"type": "result", "body": result.as_dict()})
        except Exception:
            await queue.put({"type": "error", "message": "The service is unavailable right now. Please try again later."})
        finally:
            await queue.put(None)

    async def events():
        task = asyncio.create_task(run())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
        finally:
            await task

    return StreamingResponse(events(), media_type="text/event-stream")


_ERROR_TYPES = (
    ("network", "Network connection failed", "The service could not reach the provider."),
    ("timeout", "The provider timed out", "The provider did not answer within 30 seconds."),
    ("forbidden", "The provider refused access", "The provider returned 403, so the call was not allowed."),
    ("authentication", "The provider rejected the sign-in", "The key or the deployment name was not accepted."),
    ("quota", "The quota or token limit was reached", "The account is out of quota, rate, or context tokens."),
    ("unavailable", "The provider was unavailable", "The provider returned a server error, such as 500 or 503."),
    ("invalid_json", "The provider reply was not usable JSON", "The model reply could not be read as the expected JSON object."),
    ("upstream", "Another provider failure", "The provider failed in a way that does not match the classes above."),
    ("other", "Other", "The error was recorded without a class that matches the categories above."),
)


def _stats_page(info: dict, cells: int) -> str:
    requests = int(info.get("requests") or 0)
    latency = int(info.get("latencyMsSum") or 0)
    average = latency // requests if requests else 0
    unsupported = int(info.get("refusals") or 0)
    fallbacks = int(info.get("fallbacks") or 0)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Benefit service statistics</title>
<style>
body {{ font-family: sans-serif; margin: 2rem; color: #1c1c1c; line-height: 1.5; }}
table {{ border-collapse: collapse; margin: 0.5rem 0 1.5rem; }}
td, th {{ border: 1px solid #ccc; padding: 0.4rem 0.8rem; text-align: left; }}
h2 {{ margin: 1.6rem 0 0.6rem; }}
p {{ margin: 0 0 0.75rem; max-width: 40rem; }}
details {{ margin: 0.35rem 0 0.9rem; }}
summary {{ cursor: pointer; font-weight: 600; }}
details p {{ margin: 0.6rem 0 0.2rem; }}
</style>
</head>
<body>
<h1>Benefit service statistics</h1>
<p>Read from the operational log of this server. Questions, answers, and rejected values are not shown.</p>
<table>
<tr><th>Benefit cells</th><td>{cells}</td></tr>
<tr><th>Requests</th><td>{requests}</td></tr>
<tr><th>Fallbacks</th><td>{fallbacks}</td></tr>
<tr><th>Rejected information</th><td>{unsupported}</td></tr>
<tr><th>Provider errors</th><td>{int(info.get("errors") or 0)}</td></tr>
<tr><th>Average latency</th><td>{average} ms</td></tr>
<tr><th>Alert (errors ≥ 25%, requests ≥ 5)</th><td>{_cell(info.get("alert") or "none")}</td></tr>
</table>
<h2>Fallbacks</h2>
<p>A fallback is a question where no particular subject was identified.</p>
<p>A high number can show that the knowledge base can be enriched to target more subjects, because the required subject was not found.</p>
<h2>Rejected information</h2>
<p>Rejected information is a discount whose origin could not be traced.</p>
<p>It is a price, a percentage, a shekel amount, or a free-of-charge claim in the draft that is not written in the quoted benefit.</p>
<p>Unsupported benefit figures are omitted. The member sees the quoted benefit, or a sentence that The knowledge base does not support that query.</p>
<p>A high number can help point to hallucinations before they reach the consumer.</p>
<p>Citing a discount that does not exist is a poor customer experience.</p>
<h2>Provider errors</h2>
<p>A provider error is a turn that ended because the model service failed.</p>
{_error_folds(info.get("errorClasses"))}
</body>
</html>
"""


def _error_folds(classes) -> str:
    counts = classes if isinstance(classes, dict) else {}
    blocks = []
    for key, title, meaning in _ERROR_TYPES:
        count = int(counts.get(key) or 0)
        blocks.append(
            f"<details><summary>{_cell(title)} ({count})</summary><p>{_cell(meaning)}</p></details>"
        )
    return "\n".join(blocks)


def _cell(value) -> str:
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _dependencies(progress=None) -> dict:
    return {
        "chat": _live_chat(),
        "embedder": _live_embedder(),
        "catalog": CATALOG,
        "log_path": LOG_PATH,
        "interaction_path": INTERACTION_PATH,
        "vector_cache": VECTORS,
        "vector_path": VECTOR_PATH,
        "catalog_sentences": SENTENCES,
        "progress": progress,
    }


_AZURE_CLIENTS: dict[tuple[str, str, str], object] = {}


def _azure_client():
    """One client for chat and embeddings. A new completion does not open another client."""
    endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "")
    key = os.environ.get("AZURE_OPENAI_API_KEY", "")
    version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21")
    if not endpoint or not key:
        return None
    signature = (endpoint, key, version)
    client = _AZURE_CLIENTS.get(signature)
    if client is None:
        from openai import AsyncAzureOpenAI

        client = AsyncAzureOpenAI(azure_endpoint=endpoint, api_key=key, api_version=version)
        _AZURE_CLIENTS[signature] = client
    return client


def _live_chat():
    mini = os.environ.get("AZURE_OPENAI_MINI_DEPLOYMENT", "")
    gpt = os.environ.get("AZURE_OPENAI_GPT_DEPLOYMENT", "")

    class _Chat:
        async def complete(self, messages, deployment: str):
            name = mini if deployment == "gpt-4o-mini" else gpt
            client = _azure_client()
            if client is None or not name:
                from phase2.handler import UpstreamError

                raise UpstreamError("Azure OpenAI credentials are missing.")
            try:
                response = await client.chat.completions.create(
                    model=name,
                    temperature=0,
                    response_format={"type": "json_object"},
                    messages=messages,
                    timeout=30,
                )
            except Exception as exc:
                from phase2.handler import UpstreamError

                raise UpstreamError(str(exc)) from exc
            return response.choices[0].message.content

    return _Chat()


def _live_embedder():
    deployment = os.environ.get("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "")

    class _Embed:
        async def embed(self, text: str) -> list[float]:
            vectors = await self.embed_many([text])
            return vectors[0]

        async def embed_many(self, texts: list[str]) -> list[list[float]]:
            if not texts:
                return []
            client = _azure_client()
            if client is None or not deployment:
                raise RuntimeError("The embedding deployment is not configured.")
            ordered: list[list[float]] = []
            for start in range(0, len(texts), 16):
                chunk = texts[start : start + 16]
                response = await client.embeddings.create(model=deployment, input=chunk, timeout=30)
                rows = sorted(response.data, key=lambda item: item.index)
                ordered.extend(list(item.embedding) for item in rows)
            return ordered

    return _Embed()
