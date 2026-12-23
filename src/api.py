"""FastAPI application for image inspection and human-reviewed report generation.

This module provides the HTTP interface for the GenAI quality laboratory. It
accepts an uploaded image, runs the image-inspection and language-model graph,
stores the draft and supporting data in memory, and allows a reviewer to
approve or revise the generated report before exporting it as Markdown.

Endpoints:
    - ``GET /``: Serves the browser-based application.
    - ``POST /inspect``: Inspect an uploaded image and create a draft report.
    - ``POST /review/{report_id}``: Approve or request revisions to a draft.
    - ``GET /report/{report_id}``: Download an approved report as Markdown.

Reports are intentionally kept only in process memory in ``reports`` and are
lost when the application restarts. The language-model workflow is executed
with a report-specific thread ID so that review commands resume the correct
LangGraph state.
"""

from datetime import date
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi.responses import FileResponse, Response
from src.pdf import build_pdf

import ollama
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from langgraph.graph import END
from langgraph.types import Command
from PIL import Image
from pydantic import BaseModel

from src import assistant, config, inference

app = FastAPI()
graph = assistant.build_graph()
reports = {}  # in memory: lost on restart


class Review(BaseModel):
    action: Literal["approve", "revise"]
    text: str
    reviewer: str = ""


def run_graph(value, report_id):
    cfg = {"configurable": {"thread_id": report_id}}
    try:
        graph.invoke(value, cfg)
    except (ConnectionError, ollama.ResponseError) as error:
        raise HTTPException(503, f"LLM unavailable: {error}") from error
    return graph.get_state(cfg).values


def get_report(report_id):
    if report_id not in reports:
        raise HTTPException(404, "Unknown report")
    return reports[report_id]


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "index.html")


@app.post("/inspect")
def inspect(file: UploadFile):
    if file.size > 10_000_000:
        raise HTTPException(413, "Image larger than 10 MB")
    try:
        image = Image.open(file.file).convert("RGB")
    except (OSError, Image.DecompressionBombError) as error:
        raise HTTPException(400, "Invalid image") from error
    try:
        result = inference.inspect(image)
        table = assistant.build_table()
    except FileNotFoundError as error:
        raise HTTPException(503, f"Missing file: {error.filename}") from error

    summary = ", ".join(f"{k}: {v}" for k, v in result.items())
    facts = f"{assistant.CONTEXT}\n\nInspected image: {summary}\n\n{table}"
    report_id = uuid4().hex
    state = run_graph({"facts": facts, "attempts": 0, "messages": [
        {"role": "system", "content": assistant.SYSTEM},
        {"role": "user", "content": facts}]}, report_id)
    reports[report_id] = {"summary": summary, "table": table, "final": None}
    
    return {"id": report_id, "details": result,
            "text": state["text"], "issues": state["issues"]}


@app.post("/review/{report_id}")
def review(report_id: str, body: Review):
    report = get_report(report_id)
    if report["final"]:
        raise HTTPException(409, "Already approved")
    if body.action == "approve" and not body.reviewer.strip():
        raise HTTPException(400, "Reviewer name required")
    if not body.text.strip():
        raise HTTPException(400, "Text is empty")
    state = run_graph(Command(resume=body.model_dump()), report_id)
    approved = state.get("next") == END
    if approved:
        footer = (f"Drafted by {config.LLM_MODEL}, validated by {body.reviewer} "
                  f"on {date.today()}.")
        report["final"] = build_pdf(
            report["summary"], report["table"], state["text"], footer)
    return {"approved": approved, "text": state["text"], "issues": state["issues"]}


@app.get("/report/{report_id}")
def export(report_id: str):
    report = get_report(report_id)
    if not report["final"]:
        raise HTTPException(409, "Report not approved yet")
    return Response(report["final"], media_type="application/pdf", headers={
        "Content-Disposition": 'attachment; filename="report.pdf"'})