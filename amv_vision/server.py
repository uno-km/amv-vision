# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""`amv-vision serve`: a picture and a question in, an answer out, over HTTP.

POST /v1/describe          {"image": "<base64 or data: address>", "prompt": "...", "max_tokens": 150}
POST /v1/chat/completions  the picture request of OpenAI, with the picture as a data: address
"""

import base64
import binascii
import importlib.util
import logging
import math
import os
import tempfile
import threading
import time

from ._serverkit import JsonHandler, ServerKit, ServerOptions, run_server
from .errors import AmevaTermuxError, RuntimeNotFoundError

logger = logging.getLogger("amv_vision.server")

ACTIONS = {
    ("GET", "/"): "open the page",
    ("GET", "/v1/models"): "list the models",
    ("POST", "/v1/describe"): "ask about a picture",
    ("POST", "/v1/chat/completions"): "ask about a picture",
}
STATUS_POLLS = ("/health",)


class BadRequest(ValueError):
    """The text goes to the client."""


def _picture(text):
    """The bytes of a picture. Only data: addresses: the server fetches nothing for a client and opens no files by name."""
    if not isinstance(text, str) or not text:
        raise BadRequest("A picture is missing: send it as base64 or as a data: address")
    if text.startswith("data:"):
        head, _, text = text.partition(",")
        if not head.endswith(";base64"):
            raise BadRequest("The data: address of the picture must be base64")
    elif text[:8].lower().startswith(("http:", "https:", "file:")):
        raise BadRequest("Send the picture itself (base64 or a data: address), not its address")
    try:
        return base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        raise BadRequest("The picture is not valid base64")


def _number(data, name, default, kind, low, high):
    value = data.get(name)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high or (kind is int and value != int(value)):
        raise BadRequest("'%s' must be %s from %g to %g" % (name, "a whole number" if kind is int else "a number", low, high))
    return kind(value)


def _chat(data):
    """(picture, question) of the last user message of an OpenAI request."""
    messages = data.get("messages")
    last = messages[-1] if isinstance(messages, list) and messages else None
    parts = last.get("content") if isinstance(last, dict) else None
    if not isinstance(parts, list) or not all(isinstance(p, dict) for p in parts):
        raise BadRequest("The last message needs a content list with a text and an image_url")
    pictures = [p.get("image_url") for p in parts if p.get("type") == "image_url"]
    pictures = [p.get("url") if isinstance(p, dict) else p for p in pictures]
    texts = [p.get("text") for p in parts if p.get("type") == "text"]
    if len(pictures) != 1 or not all(isinstance(t, str) for t in texts):
        raise BadRequest("The last message needs exactly one image_url")
    return pictures[0], " ".join(texts).strip() or None


class VisionHandler(JsonHandler):
    engine = None      # an amv_vision.vlm.api.VLMContext
    model = ""
    lock = None        # one picture at a time

    def get(self, path):
        if path == "/":
            self.send(_PAGE.encode("utf-8"), content_type="text/html; charset=utf-8")
        elif path == "/health":
            self.send({"status": "ok", "service": "amv-vision"})
        elif path == "/v1/models":
            self.send({"object": "list", "data": [{"id": self.model, "object": "model", "created": int(time.time()), "owned_by": "uno-km"}]})
        else:
            self.error(404, "Not found. POST /v1/describe answers questions about a picture")

    def post(self, path, data):
        if path not in ("/v1/describe", "/v1/chat/completions"):
            return self.error(404, "Not found. POST /v1/describe answers questions about a picture")
        chat = path == "/v1/chat/completions"
        try:
            if chat and data.get("stream"):
                raise BadRequest("'stream' is not available: the answer comes in one piece")
            picture, prompt = _chat(data) if chat else (data.get("image"), data.get("prompt"))
            if prompt is not None and (not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4000):
                raise BadRequest("'prompt' must be a text of 1 to 4000 characters")
            result = self._ask(_picture(picture), prompt, _number(data, "max_tokens", 150, int, 1, 2048), _number(data, "temperature", 0.2, float, 0, 5))
        except BadRequest as error:
            return self.error(400, str(error))
        except AmevaTermuxError as error:
            logger.warning("No answer: %s", error)
            return self.error(422, str(error).replace(os.path.expanduser("~"), "~"))
        except Exception as error:
            logger.exception("No answer")
            return self.error(500, "The engine failed: %s" % type(error).__name__)
        if chat:
            self.send({"id": "chatcmpl-%d" % time.time_ns(), "object": "chat.completion", "created": int(time.time()), "model": self.model,
                       "choices": [{"index": 0, "message": {"role": "assistant", "content": result.text}, "finish_reason": result.finish_reason}]})
        else:
            self.send(result.to_dict())

    def _ask(self, picture, prompt, max_tokens, temperature):
        from .io.loader import load_image
        handle, path = tempfile.mkstemp(prefix="amv-vision-")
        try:
            with os.fdopen(handle, "wb") as file:
                file.write(picture)
            try:
                pixels = load_image(path)
            except (RuntimeError, MemoryError):  # Pillow is missing, no memory: not the fault of the picture
                raise
            except Exception as error:  # Pillow has many, some of them direct children of Exception
                raise BadRequest("The picture cannot be read: %s" % type(error).__name__)
        finally:
            os.remove(path)
        with self.lock:
            return self.engine.describe(pixels, prompt=prompt, max_tokens=max_tokens, temperature=temperature)


def serve(engine, model, host="127.0.0.1", port=8775, options=None):
    """Runs the server until Ctrl+C. ``engine``: the result of amv_vision.vlm.api.load()."""
    if importlib.util.find_spec("amv_llamacpp") is None:  # otherwise every request would fail
        raise RuntimeNotFoundError("amv-llamacpp (pip install amv-llamacpp)")
    kit = ServerKit("amv-vision", options or ServerOptions(), ACTIONS, STATUS_POLLS, open_paths=("/health",))
    handler = type("VisionHandler", (VisionHandler,), {"engine": engine, "model": model, "lock": threading.Lock()})
    run_server(kit, handler, options.host(host) if options else host, port, "amv-vision (%s): POST /v1/describe" % model)


_PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>amv-vision</title>
<style>:root{color-scheme:light dark}body{font:16px sans-serif;margin:2em auto;max-width:34em;padding:0 1em}textarea,input,button{font:inherit;width:100%;
box-sizing:border-box;margin:.4em 0;padding:.6em}img{max-width:100%;max-height:50vh}#answer{white-space:pre-wrap}</style></head><body><h1>amv-vision</h1>
<label for="file">Picture</label><input id="file" type="file" accept="image/*"><img id="view" alt="" hidden>
<label for="prompt">Question</label><textarea id="prompt" rows="2">What is in this picture?</textarea>
<button id="go">Ask</button><p id="state" role="status"></p><p id="answer"></p>
<script>
const $ = id => document.getElementById(id); let picture = '';
$('file').onchange = () => { const f = $('file').files[0]; if (!f) return; const r = new FileReader();
  r.onload = () => { picture = r.result; $('view').src = picture; $('view').hidden = false; }; r.readAsDataURL(f); };
$('go').onclick = async () => {
  if (!picture) { $('state').textContent = 'Choose a picture first.'; return; }
  $('go').disabled = true; $('state').textContent = 'Working...'; $('answer').textContent = ''; const start = Date.now();
  try {
    const r = await fetch('/v1/describe', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({image: picture, prompt: $('prompt').value})});
    const d = await r.json(); if (!r.ok) throw new Error(d.error.message || r.status);
    $('answer').textContent = d.text; $('state').textContent = 'Ready after ' + ((Date.now() - start) / 1000).toFixed(1) + ' s';
  } catch (e) { $('state').textContent = 'Error: ' + e.message; }
  $('go').disabled = false;
};
</script></body></html>
"""
