# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""The model catalog: Python and Node.js name the same files, and a missing model is reported as absent."""
import re
from pathlib import Path

from amv_vision.vlm.cache import CATALOG, ModelCacheManager, ModelState

ROOT = Path(__file__).resolve().parents[1]


def test_node_catalog_downloads_the_same_files_as_python():
    node = set(re.findall(r"downloadUrl: '([^']+)'", (ROOT / "lib" / "cache.js").read_text(encoding="utf-8")))
    python = {a.download_url for m in CATALOG.values() for a in m.artifacts}
    assert node == python


def test_a_model_that_is_not_installed_is_absent(tmp_path):
    cache = ModelCacheManager(cache_root=str(tmp_path))
    assert cache.get_state("smolvlm-500m-q4") == ModelState.ABSENT
