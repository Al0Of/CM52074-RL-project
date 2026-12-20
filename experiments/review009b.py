"""Package EXP-009B changes and hashes without private prices, logs or weights."""
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.review007 import digest

OUT = Path("experiments/results/EXP-009B")
PRIVATE = Path("../CM52074-EXP009B")
INTERRUPTED = Path("../CM52074-EXP009B-interrupted")
ARCHIVE = Path("EXP-009B-independent-review.zip")
NEW = ["experiments/exp009b.py", "experiments/levels009b.py", "experiments/probe009b.py", "experiments/report009b.py",
       "experiments/review009b.py", "tests/test_exp009b.py"]


def hashes(root):
    return "".join(f"{digest(p.read_bytes())}  {p.relative_to(root).as_posix()}\n"
                   for p in sorted(root.rglob("*")) if p.is_file())


def package():
    head = subprocess.check_output(["git", "rev-parse", "HEAD"])
    assert head.startswith(b"167d87b")
    tracked = subprocess.check_output(["git", "diff", "--name-only", "HEAD"]).decode().split()
    files = [Path(f) for f in tracked + NEW + ["tests/requirements-lock.txt"]]
    files += sorted(f for f in OUT.rglob("*") if f.is_file())
    for f in ("README.md", "METHODS.md", "LITERATURE.md", "REPRODUCE.md", "checks.txt", "protocol.sha256",
              "hypotheses.csv", "candidates.csv", "replication.csv", "per_seed.csv", "paired.csv"):
        assert OUT / f in files, f
    payload = {p.as_posix(): p.read_bytes() for p in files}
    payload["audit/base.txt"] = head
    payload["audit/tracked.patch"] = subprocess.check_output(["git", "diff", "HEAD", "--", *tracked])
    assert len(list(PRIVATE.glob("train/*/completed.json"))) == 9
    assert len(list(PRIVATE.glob("validation/*/completed.json"))) == 9 * 12 + 3 * 12 + 5
    assert len(list(PRIVATE.glob("training/*/completed.json"))) == 9 * 4 + 5
    assert len(list(PRIVATE.glob("levels/*/completed.json"))) == 12
    payload["audit/private009b.sha256"] = hashes(PRIVATE).encode()
    payload["audit/interrupted009b.sha256"] = hashes(INTERRUPTED).encode()
    with ZipFile(ARCHIVE, "w", ZIP_DEFLATED) as z:
        for name, data in payload.items():
            z.writestr(name, data)
        z.writestr("audit/files.sha256", "".join(f"{digest(data)}  {name}\n" for name, data in payload.items()))
    with ZipFile(ARCHIVE) as z:
        assert z.testzip() is None
        for line in z.read("audit/files.sha256").decode().splitlines():
            expected, name = line.split("  ")
            assert digest(z.read(name)) == expected
    print(ARCHIVE, len(payload), "checksums,", len(payload["audit/private009b.sha256"].splitlines()),
          "private hashes,", len(payload["audit/interrupted009b.sha256"].splitlines()), "interrupted hashes",
          digest(ARCHIVE.read_bytes()))


if __name__ == "__main__":
    package()
