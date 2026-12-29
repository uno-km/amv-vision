# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""The answer in the console output of llama-cli."""

import re

_STATS = re.compile(r"\s*\[ Prompt: [\d.]+ t/s \| Generation: [\d.]+ t/s \]\s*(?:Exiting\.\.\.)?\s*$")
_STOP_TOKENS = ("<|im_end|>", "<end_of_utterance>", "<|eot_id|>", "<|end_of_text|>", "</s>")


def clean_answer(stdout: str, prompt: str) -> str:
    """llama-cli prints a banner, the prompt as "> ..." (cut after 500 bytes), a spinner that erases itself
    with backspaces, the answer, a timing line and "Exiting...". Every character of the answer is kept."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", stdout).replace("\r\n", "\n")
    while "\x08" in text:
        text, count = re.subn(r"[^\x08]\x08", "", text)
        if not count:
            text = text.replace("\x08", "")
    if "available commands:" in text:
        prompt = prompt.replace("\r\n", "\n")
        raw = prompt.encode("utf-8")
        if len(raw) > 500:
            shown = raw[:500].decode("utf-8", "replace").rstrip("\ufffd")
            echo = re.compile(r"\n> " + re.escape(shown) + r"\ufffd* \.\.\. \(truncated\)\n")
        else:
            echo = re.compile(r"\n> " + re.escape(prompt) + r"\n")
        found = echo.search(text)
        if not found:
            raise RuntimeError("[FAIL-FAST] llama-cli output could not be read: the echo of the prompt was not found.")
        text = re.sub(r"\s*Exiting\.\.\.\s*$", "", _STATS.sub("", text[found.end():]))
    for token in _STOP_TOKENS:
        text = text.replace(token, "")
    return text.strip()
