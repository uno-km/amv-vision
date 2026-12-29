"""The answer to a picture question keeps every character. The cases are shared with tests/answer.test.js."""

import json
from pathlib import Path

import pytest

from amv_vision.vlm.output import clean_answer

CASES = json.loads((Path(__file__).parent / "helpers" / "llama_cli_output.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_answer(case):
    assert clean_answer(case["stdout"], case["prompt"]) == case["answer"]


def test_unknown_layout_is_an_error():
    with pytest.raises(RuntimeError, match="echo of the prompt"):
        clean_answer(CASES[0]["stdout"], "another prompt")
