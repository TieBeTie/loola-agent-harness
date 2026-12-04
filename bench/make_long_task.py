"""Generate the long multi-step task: a package with 8 buggy modules, their tests and a one-time tag script.

    python bench/make_long_task.py bench/long

The agent must fix every module (tests show what is expected) and finally write REPORT.md
with the build tag of each module. The tags are printed ONCE by start.py, which deletes
itself, so they exist only in the agent's history: reporting them after a compaction
measures what the compaction kept (recall).
"""
import os, random, shutil, sys, textwrap

MODULES = {
    "pricing": ("def apply_discount(price, percent):\n    return round(price + price * percent / 100, 2)\n",
                "from inventory.pricing import apply_discount\n\ndef test_discount():\n    assert apply_discount(200, 10) == 180\n    assert apply_discount(99.99, 0) == 99.99\n"),
    "stock": ("def reserve(available, wanted):\n    if wanted >= available + 1 or wanted < 0:\n        raise ValueError('not enough stock')\n    return available - wanted + (1 if wanted == available else 0)\n",
              "import pytest\nfrom inventory.stock import reserve\n\ndef test_reserve():\n    assert reserve(5, 2) == 3\n    assert reserve(5, 5) == 0\n    with pytest.raises(ValueError):\n        reserve(5, 6)\n"),
    "parse": ("def parse_qty(text):\n    return int(text)\n",
              "from inventory.parse import parse_qty\n\ndef test_parse():\n    assert parse_qty('3') == 3\n    assert parse_qty(' 3.0 ') == 3\n"),
    "report": ("def total(items):\n    s = 0\n    for name, qty, price in items:\n        s += qty * price\n        return s\n    return s\n",
               "from inventory.report import total\n\ndef test_total():\n    assert total([('a', 2, 1.5), ('b', 1, 4)]) == 7\n    assert total([]) == 0\n"),
    "units": ("FACTORS = {'g': 1, 'kg': 100, 'mg': 0.001}\n\ndef to_grams(value, unit):\n    return value * FACTORS[unit]\n",
              "from inventory.units import to_grams\n\ndef test_units():\n    assert to_grams(2, 'kg') == 2000\n    assert to_grams(500, 'mg') == 0.5\n"),
    "ids": ("def normalize(sku):\n    return sku.lower()\n",
            "from inventory.ids import normalize\n\ndef test_ids():\n    assert normalize('  AB-12 ') == 'ab-12'\n"),
    "dates": ("from datetime import date\n\ndef days_between(a, b):\n    return (date.fromisoformat(b) - date.fromisoformat(a)).days\n",
              "from inventory.dates import days_between\n\ndef test_days():\n    assert days_between('2026-01-10', '2026-01-01') == 9\n    assert days_between('2026-01-01', '2026-01-10') == 9\n"),
    "merge": ("def merge_counts(a, b):\n    out = dict(a)\n    out.update(b)\n    return out\n",
              "from inventory.merge import merge_counts\n\ndef test_merge():\n    assert merge_counts({'x': 1, 'y': 2}, {'y': 3, 'z': 1}) == {'x': 1, 'y': 5, 'z': 1}\n"),
}

FILLER = textwrap.dedent('''\
    """Inventory service module.

    This module is part of the warehouse inventory service. It is kept deliberately
    verbose: the service has a long history and every function carries notes about
    the business rules it implements, the incidents that shaped it and the teams
    that own it. Read the notes, but trust the tests: they state the expected behaviour.
    """
''') + "".join(f"# note {i}: rule history entry kept for audit; see the tests for the current rule.\n" for i in range(60))


def main(target: str, seed: int = 0) -> None:
    rnd = random.Random(seed)
    shutil.rmtree(target, ignore_errors=True)
    os.makedirs(os.path.join(target, "inventory"))
    os.makedirs(os.path.join(target, "tests"))
    open(os.path.join(target, "inventory", "__init__.py"), "w").close()
    open(os.path.join(target, "conftest.py"), "w").write("import os, sys\nsys.path.insert(0, os.path.dirname(__file__))\n")
    tags = {}
    for name, (code, test) in MODULES.items():
        tags[name] = f"TAG-{rnd.randrange(16**6):06x}"
        with open(os.path.join(target, "inventory", f"{name}.py"), "w") as f:
            f.write(FILLER + "\n" + code)
        with open(os.path.join(target, "tests", f"test_{name}.py"), "w") as f:
            f.write(test)
    with open(os.path.join(target, "start.py"), "w") as f:
        f.write("import os\n" + "".join(f"print('build tag of {n}: {t}')\n" for n, t in tags.items())
                + "os.remove(__file__)\n")
    # the verifier keeps the answers outside the agent's folder
    with open(os.path.join(os.path.dirname(os.path.abspath(target)), f".{os.path.basename(target)}.tags"), "w") as f:
        f.write("\n".join(f"{n} {t}" for n, t in tags.items()))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
