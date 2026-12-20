"""Package EXP-010B changes and hashes without private logs or weights.

Base: commit f95afa0 plus the EXP-010 overlay (EXP-010-independent-review.zip). The EXP-010 code that
EXP-010B imports is included for convenience, and every EXP-010 overlay file is hashed so the base
can be compared with that archive.
"""
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.review007 import digest

OUT = Path("experiments/results/EXP-010B")
PRIVATE = Path("../CM52074-EXP010B")
ARCHIVE = Path("EXP-010B-independent-review.zip")
NEW = ["experiments/exp010b.py", "experiments/report010b.py", "experiments/review010b.py",
       "tests/test_exp010b.py", "experiments/AREA3.md"]
BASE = ["scripts/PPO.py", "experiments/levels010.py", "experiments/report010.py", "experiments/check010.py",
        "experiments/exp010.py", "experiments/probe010.py", "experiments/review010.py", "tests/test_exp010.py"]


def hashes(root):
    return "".join(f"{digest(p.read_bytes())}  {p.relative_to(root).as_posix()}\n"
                   for p in sorted(root.rglob("*")) if p.is_file())


def package():
    head = subprocess.check_output(["git", "rev-parse", "HEAD"])
    assert head.startswith(b"f95afa0")
    tracked = subprocess.check_output(["git", "diff", "--name-only", "HEAD"]).decode().split()
    assert tracked == ["experiments/EXPERIMENTS.md"], tracked
    files = [Path(f) for f in tracked + NEW + BASE + ["tests/requirements-lock.txt"]]
    files += sorted(f for f in OUT.rglob("*") if f.is_file())
    for f in ("README.md", "REPRODUCE.md", "checks.txt", "protocol.sha256", "reuse_A.csv", "gates.csv",
              "decisions.csv", "l1_learns.csv", "paired.csv", "mechanics.csv", "hypotheses.csv", "curves.csv",
              "l1_learning_and_mechanics.png"):
        assert OUT / f in files, f
    payload = {p.as_posix(): p.read_bytes() for p in files}
    payload["audit/base.txt"] = head
    payload["audit/tracked.patch"] = subprocess.check_output(["git", "diff", "HEAD", "--", *tracked])
    exp010 = sorted(Path("experiments/results/EXP-010").rglob("*"))
    payload["audit/exp010_overlay.sha256"] = "".join(
        f"{digest(p.read_bytes())}  {p.as_posix()}\n" for p in [Path(b) for b in BASE] + exp010 if p.is_file()).encode()
    assert len(list(PRIVATE.glob("levels/*/completed.json"))) == 24
    payload["audit/private010b.sha256"] = hashes(PRIVATE).encode()
    with ZipFile(ARCHIVE, "w", ZIP_DEFLATED) as z:
        for name, data in payload.items():
            z.writestr(name, data)
        z.writestr("audit/files.sha256", "".join(f"{digest(data)}  {name}\n" for name, data in payload.items()))
    with ZipFile(ARCHIVE) as z:
        assert z.testzip() is None
        for line in z.read("audit/files.sha256").decode().splitlines():
            expected, name = line.split("  ")
            assert digest(z.read(name)) == expected
    print(ARCHIVE, len(payload), "checksums,", len(payload["audit/private010b.sha256"].splitlines()),
          "private hashes", digest(ARCHIVE.read_bytes()))


if __name__ == "__main__":
    package()
