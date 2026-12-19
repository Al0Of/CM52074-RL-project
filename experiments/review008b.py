"""Package EXP-008B changes and hashes without private prices, logs or weights."""
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.review007 import digest

OUT = Path("experiments/results/EXP-008B")
PRIVATE = Path("../CM52074-EXP008B")
ARCHIVE = Path("EXP-008B-independent-review.zip")


def package():
    head = subprocess.check_output(["git", "rev-parse", "HEAD"])
    assert head.startswith(b"e2607e2")
    tracked = ["experiments/EXPERIMENTS.md", "scripts/TD3.py"]
    files = [Path(f) for f in tracked+["tests/test_exp008b.py", "tests/requirements-lock.txt"]]
    files += sorted(Path("experiments").glob("*008b.py"))
    files += sorted(f for f in OUT.rglob("*") if f.is_file())
    for f in ("README.md", "METHODS.md", "LITERATURE.md", "decisions.csv", "paired.csv", "checks.txt",
              "protocol.sha256"):
        assert OUT/f in files, f
    payload = {p.as_posix(): p.read_bytes() for p in files}
    payload["audit/base.txt"] = head
    payload["audit/tracked.patch"] = subprocess.check_output(["git", "diff", "HEAD", "--", *tracked])
    with ZipFile("EXP-008-independent-review.zip") as z:
        payload["audit/private008.sha256"] = z.read("audit/private008.sha256")
    assert len(list(PRIVATE.glob("train/*/completed.json"))) == 12
    assert len(list(PRIVATE.glob("validation/*/completed.json"))) == 70
    assert len(list(PRIVATE.glob("synthetic/*/completed.json"))) == 36
    private = "".join(f"{digest(p.read_bytes())}  {p.relative_to(PRIVATE).as_posix()}\n"
                      for p in sorted(PRIVATE.rglob("*")) if p.is_file())
    payload["audit/private008b.sha256"] = private.encode()
    with ZipFile(ARCHIVE, "w", ZIP_DEFLATED) as z:
        for name, data in payload.items():
            z.writestr(name, data)
        z.writestr("audit/files.sha256", "".join(f"{digest(data)}  {name}\n" for name, data in payload.items()))
    with ZipFile(ARCHIVE) as z:
        assert z.testzip() is None
        for line in z.read("audit/files.sha256").decode().splitlines():
            expected, name = line.split("  ")
            assert digest(z.read(name)) == expected
    print(ARCHIVE, len(payload), "checksums,", len(private.splitlines()), "private hashes",
          digest(ARCHIVE.read_bytes()))


if __name__ == "__main__":
    package()
