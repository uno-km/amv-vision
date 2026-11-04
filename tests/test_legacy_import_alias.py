# SPDX-License-Identifier: Apache-2.0
"""The deprecated termux_vision import name must keep resolving to amv_vision."""
import importlib
import subprocess
import sys
import warnings


def test_old_import_name_aliases_new_package():
    for name in [m for m in list(sys.modules) if m == "termux_vision" or m.startswith("termux_vision.")]:
        del sys.modules[name]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        old = importlib.import_module("termux_vision")
    new = importlib.import_module("amv_vision")
    assert old is new
    assert any(issubclass(w.category, DeprecationWarning) and "amv_vision" in str(w.message) for w in caught)


def test_old_submodule_is_same_object():
    new = importlib.import_module("amv_vision.exceptions")
    old = importlib.import_module("termux_vision.exceptions")
    assert old is new


def test_old_import_in_fresh_interpreter():
    code = "import warnings; warnings.simplefilter('error', DeprecationWarning)\n" \
           "try:\n    import termux_vision\nexcept DeprecationWarning:\n    print('warned')\n"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "warned" in out.stdout
