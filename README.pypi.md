# AMV-Vision: On-Device Computer Vision & Multimodal VLM Framework

[![PyPI](https://img.shields.io/pypi/v/amv-vision.svg?style=flat-square&color=0369a1)](https://pypi.org/project/amv-vision/)
[![Python](https://img.shields.io/pypi/pyversions/amv-vision.svg?style=flat-square)](https://pypi.org/project/amv-vision/)
[![npm](https://img.shields.io/npm/v/amv-vision.svg?style=flat-square&color=b91c1c)](https://www.npmjs.com/package/amv-vision)
[![License](https://img.shields.io/badge/License-Apache_2.0-004499.svg?style=flat-square)](https://github.com/uno-km/amv-vision)

> Computer vision utilities (image I/O, filters, Canny, face detection) and vision-language model (VLM) inference through llama.cpp, for Android Termux and other Linux systems.

## Installation and quick start

Describe a picture with SmolVLM-500M (about 545 MB of model files):

```bash
pkg install python python-numpy python-pillow
pip install amv-vision
amv-llama install                                 # llama.cpp engine (from the amv-llamacpp dependency)
amv-vision model install smolvlm-500m-q4
amv-vision vlm photo.jpg -m smolvlm-500m-q4 -p "What is in this picture?"
```

The last command prints a header such as `[VLM Result | backend=cpu]` (with tokens per second when the engine reports them) and then the answer.

The image utilities need no model and no engine:

```bash
amv-vision info photo.jpg
amv-vision canny photo.jpg -o edges.png
amv-vision detect-face photo.jpg -o face.jpg
amv-vision doctor
amv-vision benchmark
```

`detect-face` downloads a small ONNX face model on first use and uses it when `onnxruntime` is installed (`pkg install python-onnxruntime`); otherwise it falls back to a simple cascade heuristic. `canny` runs in NumPy by default; `--cpu` and `--gpu` need the native libraries that `amv-vision install` provisions, and stop with an error without them.

`smolvlm-500m-q4` is the catalog name; the files it downloads are the Q8_0 quantization.

## Python

```python
import amv_vision as tv

image = tv.io.load_image("photo.jpg")
gray = tv.transforms.to_grayscale(image)
edges = tv.cv.canny(gray, low_threshold=40, high_threshold=120)
tv.io.save_image(edges, "edges.png")

for face in tv.detect_faces(image):
    print(face.bbox.to_xywh(), face.score)

with tv.vlm.load("smolvlm-500m-q4", allow_download=True) as engine:
    result = engine.describe("photo.jpg", prompt="What is in this picture?", max_tokens=100)
    print(result.text)
    print(result.metrics.backend, result.metrics.tokens_per_second)
```

`load()` takes `model_id` or `model_path` (with `mmproj_path`), `device` (`auto`, `cpu`, `gpu`, `vulkan`), `threads`, `allow_download`, `context_limit`, `ngl`. `describe()` returns a `VLMResult`: `text`, `finish_reason`, `word_count`, `metrics`, `warnings`, and `to_dict()`.

## Server

`amv-vision serve` answers questions about pictures for other programs and for a small page in the browser: `http://127.0.0.1:8775/`. It serves this device only. `--network --api-key auto` opens it to other devices with a key. The terminal and a folder record who connects and what they do, and `--connector my_file.py` or `--webhook URL` add your own functions. Requests and all options: `docs/SERVER.md` in the repository, or `amv-vision serve --help`.

## GPU

`--device auto` uses the CPU when `amv-runtime` is not installed, and on Mali GPUs. `-d gpu` (or `vulkan`) needs `amv-runtime` and a Vulkan build of llama.cpp, and stops with an error otherwise.

```bash
pip install "amv-vision[gpu]"
amv-vision vlm photo.jpg -m smolvlm-500m-q4 -d gpu
```

## Options

Shared options of `canny`, `vlm`, `benchmark`: `-d`, `--device`, `-b`, `--backend` (auto/gpu/vulkan/opencl/cpu) [auto], `--gpu`, `--cpu`, `--opencl`

| Command | Options [default] |
| :--- | :--- |
| `doctor` | `--json`, `--probe-vulkan`, `--full` |
| `model list` | `--json` |
| `model install` | `model_id` |
| `model download` | `source`, `-o`, `--output` |
| `model remove` | `model_id` |
| `info` | `image_path` |
| `canny` | shared, `image_path`, `-o`, `--output` [edges.png], `--low` [40.0], `--high` [120.0], `--resize` |
| `detect-face` | `image_path`, `-o`, `--output` [face_crop.jpg], `--json`, `--backend` (auto/neural/haar) [auto], `--score-threshold` [0.7] |
| `vlm` | shared, `image_path`, `-p`, `--prompt`, `-m`, `--model`, `--model-path`, `--mmproj`, `--runtime`, `--memory-policy` (warn/strict/unrestricted) [warn], `--allow-download`, `-t`, `--threads` [auto], `-n`, `--max-tokens` [150], `--temp`, `--temperature` [0.2], `--top-p`, `--top-k`, `--repeat-penalty` [1.2], `--presence-penalty`, `--frequency-penalty`, `--seed`, `--system-prompt`, `-q`, `--quality` (original/high/optimal/fast) [optimal], `--max-dim`, `-c`, `--ctx-size`, `--ctx`, `--ngl`, `--rpc`, `-ts`, `--tensor-split`, `--cluster-rpc-servers`, `--cluster-split-mode`, `--cluster-tensor-split`, `--json` |
| `benchmark` | shared, `image_path`, `-m`, `--model` [smolvlm-500m-q4], `--memory-policy` (warn/strict/unrestricted) [unrestricted], `--runs` [3], `--json` |
| `install` | `-y`, `-Y`, `--yes`, `-yes`, `--all`, `-a`, `--from-source`, `--force` |

`component` commands are added when `amv-component-sdk` is installed. Notes: `--seed`, `--system-prompt`, `--presence-penalty`, `--frequency-penalty` and `--runtime` are accepted but not passed to the engine by the Python package. The `--rpc`, `--tensor-split` and `--cluster-*` values are for multi-device setups and were not verified.

## License & Permissible Use

Licensed under the **Apache License, Version 2.0**.  
Copyright (c) 2026 Eunho Kim ([@uno-km](https://github.com/uno-km)) & AMEVA Open-Source Foundation (AOSF).

* [Official Documentation Portal](https://ameva.pro/lib/vision/)
* [AMEVA Open-Source Foundation](https://ameva.pro/foundation/index.html)
* [GitHub Repository](https://github.com/uno-km/amv-vision)
* [Issue Tracker](https://github.com/uno-km/amv-vision/issues)
