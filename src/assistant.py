"""Generate and validate a metal-nut inspection report with LangGraph.

Loads experiment metrics, drafts a fact-grounded summary using a local text
generation model, supports human review, and writes the approved report to Markdown.
"""

import json
import re
from datetime import date
from pathlib import Path

from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

import numpy as np
from transformers import pipeline

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
RUNS = ("baseline", "vae", "diffusion")
METRICS = ("precision", "recall", "f1", "auroc", "recall_scratch")
NUMBER = r"(?<![\w.])\d+(?:\.\d+)?(?!\w)"
SYSTEM = """You are a quality inspection assistant. Using only the facts given,
write three short sections: Analysis, Limitations, Recommendations.
Copy numbers exactly. Do not calculate new numbers or use numbered lists.
Do not claim an improvement when differences are within the standard deviations."""
CONTEXT = """Task: detect defective metal nuts (good vs defect), ResNet18.
Test set: 61 good and 45 defect images. 3 seeds. Real training defects: 29.
Synthetic images added: 110 per generator."""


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


class State(TypedDict):
    messages: list
    text: str
    issues: list
    attempts: int
    approved: bool


def build_graph(chat, facts):
    def draft(state):
        reply = chat(state["messages"], max_new_tokens=500, do_sample=False)
        message = reply[0]["generated_text"][-1]
        return {"text": message["content"], "attempts": state["attempts"] + 1,
                "messages": state["messages"] + [message]}

    def check(state):
        issues = unverified(state["text"], facts)
        messages = state["messages"]
        if issues:
            fix = f"Rewrite without these numbers, not in the facts: {issues}"
            messages = messages + [{"role": "user", "content": fix}]
        return {"issues": issues, "messages": messages}

    def review(state):
        answer = interrupt({"text": state["text"], "issues": state["issues"]})
        if answer.lower() == "approve":
            if not state["issues"]:
                return {"approved": True}
            answer = f"Remove these numbers: {state['issues']}"
        return {"attempts": 0,
                "messages": state["messages"] + [{"role": "user", "content": answer}]}

    graph = StateGraph(State)
    graph.add_node("draft", draft)
    graph.add_node("check", check)
    graph.add_node("review", review)
    graph.add_edge(START, "draft")
    graph.add_edge("draft", "check")
    graph.add_conditional_edges(
        "check", lambda s: "draft" if s["issues"] and s["attempts"] < 3 else "review",
        ["draft", "review"])
    graph.add_conditional_edges(
        "review", lambda s: END if s["approved"] else "draft", [END, "draft"])
    return graph.compile(checkpointer=InMemorySaver())


def main():
    table = build_table()
    facts = f"{CONTEXT}\n\n{table}"
    chat = pipeline("text-generation", model=MODEL, device_map="auto")
    app = build_graph(chat, facts)
    run_config = {"configurable": {"thread_id": "report"}}
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": facts}]

    state = app.invoke({"messages": messages, "attempts": 0, "approved": False},
                       run_config)
    while "__interrupt__" in state:
        print(f"\n{state['text']}\n\nUnverified numbers: {state['issues'] or 'none'}")
        answer = input("\nType 'approve' or ask for a change: ").strip()
        state = app.invoke(Command(resume=answer), run_config)

    reviewer = input("Your name: ").strip()
    Path("results/report.md").write_text(
        f"# Inspection report\n\n## Results\n\n{table}\n\n{state['text']}\n\n"
        f"---\nWritten by {MODEL}, validated by {reviewer} on {date.today()}.\n",
        encoding="utf-8")
    print("Saved results/report.md")

if __name__ == "__main__":
    main()