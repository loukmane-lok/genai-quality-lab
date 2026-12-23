"""Build and run a LangGraph quality-inspection report assistant.

The module formats experiment metrics, validates reported numbers, and supports
LLM drafting plus an interruptible human review workflow.
"""

import json
import re
from pathlib import Path
from typing import TypedDict

import numpy as np
import ollama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from src import config

RUNS = ("baseline", "vae", "diffusion")
METRICS = ("precision", "recall", "f1", "auroc", "recall_scratch")
NUMBER = r"(?<![\w.])\d+(?:\.\d+)?(?!\w)"
SYSTEM = """You are a quality inspection assistant. Using only the facts given,
write three short sections: Analysis, Limitations, Recommendations.
Copy numbers exactly. Do not calculate new numbers or use numbered lists.
Do not claim an improvement when differences are within the standard deviations."""
CONTEXT = """Task: detect defective metal nuts (good vs defect), ResNet18.
Test set: 61 good and 45 defect images. 3 seeds. Real training defects: 29.
Generators used 22 of them (no flip). Synthetic images added: 110 per generator."""


class State(TypedDict):
    facts: str
    messages: list
    text: str
    issues: list
    attempts: int
    next: str


def build_table():
    lines = ["| Run | " + " | ".join(METRICS) + " |",
             "|---" * (len(METRICS) + 1) + "|"]
    for run in RUNS:
        results = json.loads(Path(f"results/{run}.json").read_text())
        cells = []
        for metric in METRICS:
            values = [r[metric] for r in results]
            cells.append(f"{np.mean(values):.3f} ± {np.std(values):.3f}")
        lines.append(f"| {run} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def unverified(text, facts):
    return sorted(set(re.findall(NUMBER, text)) - set(re.findall(NUMBER, facts)))


def ask_llm(messages):
    response = ollama.chat(model=config.LLM_MODEL, messages=messages, think=False,
                           options={"temperature": 0, "num_predict": 500})
    return response.message.content


def draft(state):
    text = ask_llm(state["messages"])
    return {"text": text, "attempts": state["attempts"] + 1,
            "messages": state["messages"] + [{"role": "assistant", "content": text}]}


def check(state):
    issues = unverified(state["text"], state["facts"])
    messages = state["messages"]
    if issues:
        fix = f"Rewrite without these numbers, not in the facts: {issues}"
        messages = messages + [{"role": "user", "content": fix}]
    return {"issues": issues, "messages": messages}


def review(state):
    answer = interrupt("review")
    if answer["action"] == "approve":
        issues = unverified(answer["text"], state["facts"])
        return {"text": answer["text"], "issues": issues,
                "next": "review" if issues else END}
    feedback = {"role": "user", "content": answer["text"]}
    return {"attempts": 0, "next": "draft", "messages": state["messages"] + [feedback]}


def build_graph():
    graph = StateGraph(State)
    graph.add_node("draft", draft)
    graph.add_node("check", check)
    graph.add_node("review", review)
    graph.add_edge(START, "draft")
    graph.add_edge("draft", "check")
    graph.add_conditional_edges(
        "check", lambda s: "draft" if s["issues"] and s["attempts"] < 3 else "review",
        ["draft", "review"])
    graph.add_conditional_edges("review", lambda s: s["next"], ["draft", "review", END])
    return graph.compile(checkpointer=InMemorySaver())