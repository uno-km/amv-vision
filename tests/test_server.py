"""`amv-vision serve` with an engine that only looks at the size of the picture."""

import base64
import http.client
import io
import json
import threading

import pytest

pytest.importorskip("PIL")
from PIL import Image

from amv_vision import server
from amv_vision._serverkit import KitHTTPServer
from amv_vision.errors import RuntimeNotFoundError
from amv_vision.vlm.result import VLMResult


def picture(kind="PNG", size=(20, 10)):
    data = io.BytesIO()
    Image.new("RGB", size, "red").save(data, kind)
    return base64.b64encode(data.getvalue()).decode()


class Engine:
    def __init__(self):
        self.asked = []

    def describe(self, image, prompt=None, max_tokens=0, temperature=0):
        if prompt == "no engine":
            raise RuntimeNotFoundError("amv-llamacpp")
        if prompt == "crash":
            raise RuntimeError("/secret/path")
        self.asked.append((image.shape, prompt, max_tokens, temperature))
        return VLMResult(text="a red picture", finish_reason="stop")


@pytest.fixture
def ask():
    engine = Engine()
    handler = type("H", (server.VisionHandler,), {"engine": engine, "model": "small", "lock": threading.Lock()})
    httpd = KitHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def request(method, path, data=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
        connection.request(method, path, None if data is None else json.dumps(data).encode(), headers or {})
        answer = connection.getresponse()
        return answer.status, answer.read()

    request.engine = engine
    yield request
    httpd.shutdown()
    httpd.server_close()


def test_describe(ask):
    status, body = ask("POST", "/v1/describe", {"image": picture(), "prompt": "what?", "max_tokens": 9})
    assert status == 200 and json.loads(body)["text"] == "a red picture"
    assert ask("POST", "/v1/describe", {"image": "data:image/jpeg;base64," + picture("JPEG")})[0] == 200
    assert ask.engine.asked == [((10, 20, 3), "what?", 9, 0.2), ((10, 20, 3), None, 150, 0.2)]


def test_openai_request(ask):
    content = [{"type": "text", "text": "what?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + picture()}}]
    status, body = ask("POST", "/v1/chat/completions", {"model": "x", "messages": [{"role": "user", "content": content}]})
    answer = json.loads(body)
    assert status == 200 and answer["choices"][0]["message"]["content"] == "a red picture" and answer["model"] == "small"
    assert ask.engine.asked[0][1] == "what?"


@pytest.mark.parametrize("data", [
    {}, {"image": ""}, {"image": 5}, {"image": "/etc/passwd"}, {"image": "http://127.0.0.1/a.png"}, {"image": "file:///etc/passwd"},
    {"image": "data:image/png,abc"}, {"image": base64.b64encode(b"no picture").decode()}, {"image": "!!"},
    {"image": picture(), "prompt": 5}, {"image": picture(), "prompt": "a" * 4001}, {"image": picture(), "max_tokens": 0},
    {"image": picture(), "max_tokens": 1.5}, {"image": picture(), "temperature": "hot"}, {"image": picture()[:60]},
])
def test_wrong_requests(ask, data):
    status, body = ask("POST", "/v1/describe", data)
    assert status == 400 and json.loads(body)["error"]["message"]
    assert ask.engine.asked == []


@pytest.mark.parametrize("data", [
    {}, {"messages": []}, {"messages": "a"}, {"messages": [5]}, {"messages": [{"role": "user", "content": "no picture"}]},
    {"messages": [{"content": [{"type": "image_url", "image_url": {"url": "https://example.org/a.png"}}]}]},
    {"stream": True, "messages": [{"content": [{"type": "image_url", "image_url": {"url": picture()}}]}]},
])
def test_wrong_openai_requests(ask, data):
    assert ask("POST", "/v1/chat/completions", data)[0] == 400
    assert ask.engine.asked == []


def test_too_large_picture_and_missing_engine(ask):
    status, body = ask("POST", "/v1/describe", {"image": picture(size=(20000, 20000))})
    assert status == 400 and b"cannot be read" in body and ask.engine.asked == []
    status, body = ask("POST", "/v1/describe", {"image": picture(), "prompt": "no engine"})
    assert status == 422 and b"amv-llamacpp" in body


def test_no_start_without_the_engine(monkeypatch):
    monkeypatch.setattr(server.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RuntimeNotFoundError):
        server.serve(Engine(), "small", port=0)


def test_engine_error_and_other_web_sites(ask):
    status, body = ask("POST", "/v1/describe", {"image": picture(), "prompt": "crash"})
    assert status == 500 and b"secret" not in body
    assert ask("POST", "/v1/describe", {"image": picture()}, {"Origin": "http://evil.example"})[0] == 403


def test_other_addresses(ask):
    assert json.loads(ask("GET", "/health")[1])["status"] == "ok"
    assert json.loads(ask("GET", "/v1/models")[1])["data"][0]["id"] == "small"
    assert b"<title>amv-vision" in ask("GET", "/")[1]
    assert ask("GET", "/x")[0] == 404 and ask("POST", "/x", {})[0] == 404
