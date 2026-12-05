from types import SimpleNamespace

from chatbot_logic.intent_router import ChatbotRouter
from chatbot_logic.llm import GeminiAnswerer


def upload(client, name, data):
    return client.post("/upload", files={"file": (name, data)})


def test_api_key(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "test-only-key")
    assert client.get("/health").status_code == 200
    assert client.get("/analyses").status_code == 401
    assert client.get("/analyses", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/analyses", headers={"X-API-Key": "test-only-key"}).status_code == 200


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_image_upload_chat_and_files(client, png_bytes):
    result = upload(client, "a.png", png_bytes)
    assert result.status_code == 200, result.text
    body = result.json()
    assert body["object_counts"] == {"person": 1}
    assert client.get(body["annotated_url"]).status_code == 200
    assert client.get(body["heatmap_url"]).status_code == 200
    listed = client.get("/analyses").json()[0]
    assert listed["file_id"] == body["file_id"] and listed["file_type"] == "image"
    chat = client.post("/chat", json={"question": "How many objects?", "file_id": body["file_id"]}).json()
    assert chat["intent"] == "count" and "person: 1" in chat["answer"] and chat["source"] == "rules"
    assert chat["visuals"]["annotated_url"] == body["annotated_url"]


def test_video_upload(client, video_bytes):
    body = upload(client, "clip.avi", video_bytes).json()
    assert body["file_type"] == "video"
    assert body["metrics"]["sampled_frames"] == 3 and body["metrics"]["motion_score"] > 0


def test_rejects_bad_input(client, monkeypatch):
    assert upload(client, "notes.txt", b"hi").status_code == 415
    assert upload(client, "broken.png", b"not an image").status_code == 422
    monkeypatch.setattr("backend.main.MAX_UPLOAD_MB", 0)
    assert upload(client, "big.png", b"x" * 10).status_code == 413
    assert client.post("/chat", json={"question": ""}).status_code == 422
    assert client.post("/chat", json={"question": "hi", "file_id": 999999}).status_code == 404


def test_file_route_blocks_traversal(client):
    for url in ("/files/annotated/..", "/files/annotated/%2e%2e", "/files/uploads/x.png", "/files/annotated/none.jpg"):
        assert client.get(url).status_code == 404, url


def test_dataset_summary(client):
    assert "num_records" in client.get("/datasets/summary").json()
    assert client.post("/chat", json={"question": "Summarize this dataset"}).json()["intent"] == "dataset"


def test_intents_use_whole_words():
    router = ChatbotRouter(GeminiAnswerer(api_key=""))
    assert router._classify("is there anything unusual") == "anomaly"
    assert router._classify("show unusual activity regions") in {"heatmap", "anomaly"}
    assert router._classify("how much motion is there") == "motion"
    assert router._classify("describe the metadata") == "summary"


def test_gemini_answer_and_fallback():
    class Models:
        fail = False

        def generate_content(self, **kwargs):
            if self.fail:
                raise RuntimeError("down")
            return SimpleNamespace(text="Grounded answer")

    models = Models()
    router = ChatbotRouter(GeminiAnswerer(client=SimpleNamespace(models=models)))
    analysis = {"object_counts": {"car": 2}, "metrics": {}, "summary": "cars"}
    assert router.route("count objects", analysis)["answer"] == "Grounded answer"
    models.fail = True
    result = router.route("count objects", analysis)
    assert result["source"] == "rules" and "car: 2" in result["answer"]
