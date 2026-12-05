"""`import numpy.linalg` / `from numpy.linalg import ...` are accepted like `np.linalg.<name>`."""
from __future__ import annotations

import numpy as np
import pytest

from exuctrl.static_checks import check_submission


def _entry(body):
    return body + "\ndef make_controller(p): pass\n"


@pytest.mark.parametrize("code", ["from numpy.linalg import solve, inv", "import numpy.linalg as la",
                                  "import numpy.linalg\nx = numpy.linalg.solve"])
def test_numpy_linalg_imports_are_allowed(code):
    assert check_submission(_entry(code)) == []


def test_from_import_allows_exactly_what_attribute_access_allows():
    for name in [*dir(np.linalg), "_umath_linalg", "*"]:
        imp = check_submission(_entry(f"from numpy.linalg import {name}")) == []
        attr = name != "*" and check_submission(_entry(f"import numpy as np\nx = np.linalg.{name}")) == []
        assert imp == attr, name
