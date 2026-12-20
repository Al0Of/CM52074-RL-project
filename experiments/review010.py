"""Package EXP-010 changes and hashes without private prices, logs or weights."""
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.review007 import digest

OUT = Path("experiments/results/EXP-010")
PRIVATE = Path("../CM52074-EXP010")
ARCHIVE = Path("EXP-010-independent-review.zip")
NEW = ["scripts/PPO.py", "experiments/levels010.py", "experiments/exp010.py", "experiments/probe010.py",
       "experiments/report010.py", "experiments/check010.py", "experiments/review010.py", "tests/test_exp010.py", "experiments/AREA3.md"]


def hashes(root):
    return "".join(f"{digest(p.read_bytes())}  {p.relative_to(root).as_posix()}\n"
                   for p in sorted(root.rglob("*")) if p.is_file())


def package(historical=True):
    head = subprocess.check_output(["git", "rev-parse", "HEAD"])
    assert head.startswith(b"f95afa0")
    tracked = subprocess.check_output(["git", "diff", "--name-only", "HEAD"]).decode().split()
    files = [Path(f) for f in tracked + NEW + ["tests/requirements-lock.txt"]]
    files += sorted(f for f in OUT.rglob("*") if f.is_file())
    required = ["README.md", "METHODS.md", "LITERATURE.md", "REPRODUCE.md", "checks.txt", "protocol.sha256",
                "hypotheses.csv" if historical else "hypotheses_levels.csv", "levels_decisions.csv",
                "advantage_usefulness.csv", "known_answer.csv", "levels_ppo_diagnostics.png"]
    if historical:
        required += ["candidates.csv", "per_seed.csv", "paired.csv", "policy_preferences.csv"]
    for f in required:
        assert OUT / f in files, f
    payload = {p.as_posix(): p.read_bytes() for p in files}
    payload["audit/base.txt"] = head
    payload["audit/tracked.patch"] = subprocess.check_output(["git", "diff", "HEAD", "--", *tracked])
    assert len(list(PRIVATE.glob("levels/*/completed.json"))) == 24
    if historical:
        assert len(list(PRIVATE.glob("train/*/completed.json"))) == 3
        assert len(list(PRIVATE.glob("validation/*/completed.json"))) == 3 * 12 * 2 + 5
        assert len(list(PRIVATE.glob("training/*/completed.json"))) == 3 * 4 + 5
    payload["audit/private010.sha256"] = hashes(PRIVATE).encode()
    with ZipFile(ARCHIVE, "w", ZIP_DEFLATED) as z:
        for name, data in payload.items():
            z.writestr(name, data)
        z.writestr("audit/files.sha256", "".join(f"{digest(data)}  {name}\n" for name, data in payload.items()))
    with ZipFile(ARCHIVE) as z:
        assert z.testzip() is None
        for line in z.read("audit/files.sha256").decode().splitlines():
            expected, name = line.split("  ")
            assert digest(z.read(name)) == expected
    print(ARCHIVE, len(payload), "checksums,", len(payload["audit/private010.sha256"].splitlines()),
          "private hashes", digest(ARCHIVE.read_bytes()))


if __name__ == "__main__":
    package(historical="--levels-only" not in sys.argv)
