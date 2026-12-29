"""Run the bundled reference protocol. Write logs and results outside the checkout."""

import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path
from importlib import metadata
from . import cost_analysis as costs

ROOT = costs.ROOT
REF = Path(__file__).parent / "reference"


def compare_values(actual, expected, label):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), label
        for k, value in expected.items():
            compare_values(actual[k], value, f"{label}.{k}")
    elif isinstance(expected, list):
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            compare_values(a, b, f"{label}[{i}]")
    elif isinstance(expected, float):
        assert math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-9), (
            label,
            actual,
            expected,
        )
    else:
        assert actual == expected, (label, actual, expected)


def verify(out):
    with (out / "tests.log").open("w") as log:

        def call(*args):
            subprocess.run(
                [sys.executable, "-B", *args],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

        call("-m", "pip", "check")
        xml = out / "tests.xml"
        call(
            "-m",
            "pytest",
            "-q",
            "-rs",
            "-p",
            "no:cacheprovider",
            "--junitxml",
            str(xml),
            "environment_validation/test_validation.py",
            "tests/test_execution.py",
            "tests/test_env2_adapter.py",
        )
        cases = ET.parse(xml).findall(".//testcase")
        assert cases and not ET.parse(xml).findall(
            ".//skipped"
        ), "Unexpected empty suite or skipped test"
        print(len(cases), "tests passed, no skips")
    import pandas as pd
    from . import environment_checks, missing_data

    summary = costs.run(out)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    compare_values(
        environment_checks.run(out),
        json.loads((REF / "environment.json").read_text()),
        "environment",
    )
    missing_data.study(out)
    for name in ["sensitivity.csv", "selection.csv", "paths.csv"]:
        pd.testing.assert_frame_equal(
            pd.read_csv(out / name),
            pd.read_csv(REF / name),
            check_exact=False,
            rtol=1e-8,
            atol=1e-9,
        )
    print("Reference diagnostics and missing-data tables matched.")


def main():
    if not __debug__:
        raise RuntimeError("Run without Python optimisation")
    out = Path(tempfile.mkdtemp(prefix="validation-", dir=ROOT.parent))
    os.environ.update(
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"
    )
    try:
        files = (
            [
                ROOT / p
                for p in [
                    "scripts/Env2.py",
                    "experiments/financial.py",
                    "experiments/execution.py",
                    "experiments/env2_adapter.py",
                ]
            ]
            + [costs.SAMPLE]
            + sorted(REF.parent.glob("*.py"))
        )
        manifest = dict(
            system=platform.system(),
            machine=platform.machine(),
            python=sys.version.split()[0],
            packages={d.name: d.version for d in metadata.distributions()},
            sha256={str(p.relative_to(ROOT)): costs.digest(p) for p in files},
        )
        for name, ref in [
            (
                "ohlcv.csv",
                "5a38da515270d5fb7a0cc8710768fa745ef21fa5fc8cf7aba776f34d693c8162",
            ),
            (
                "prices.zip",
                "fc6a54ffdb15ebd850e5ebe62ad13368011a2d2f16ff9e26b72aca0aa0e9806a",
            ),
        ]:
            p = ROOT.parent / "CM52074-EXP003" / name
            manifest[name] = (
                "missing"
                if not p.is_file()
                else "match" if costs.digest(p) == ref else "mismatch"
            )
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
        verify(out)
        (out / "status.txt").write_text("PASS\n")
    except Exception:
        (out / "status.txt").write_text(traceback.format_exc())
        raise
    finally:
        print("Local results:", shutil.make_archive(str(out), "zip", out))


if __name__ == "__main__":
    main()
