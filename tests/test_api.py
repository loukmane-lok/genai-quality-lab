import io

from fastapi.testclient import TestClient
from PIL import Image

from src import api, assistant

client = TestClient(api.app)


def test_rejects_invalid_image():
    response = client.post("/inspect", files={"file": ("a.png", b"text")})
    assert response.status_code == 400


def test_approval_required_before_export(monkeypatch):
    monkeypatch.setattr(assistant, "ask_llm", lambda messages: "Looks fine.")
    monkeypatch.setattr(assistant, "build_table",
                        lambda: "| Run | f1 |\n|---|---|\n| baseline | 0.949 |")
    monkeypatch.setattr(api.inference, "inspect", lambda image: {
        "verdict": "GOOD", "score": "0.010", "threshold": "0.500"})
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, "PNG")

    data = client.post("/inspect", files={"file": ("a.png", buffer.getvalue())}).json()
    url = f"/report/{data['id']}"
    assert client.get(url).status_code == 409

    client.post(f"/review/{data['id']}", json={
        "action": "approve", "text": data["text"], "reviewer": "Lok"})
    assert client.get(url).content.startswith(b"%PDF")