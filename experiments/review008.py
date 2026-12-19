"""Package EXP-008 changes and hashes without private prices, logs or weights."""
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.review007 import digest

OUT = Path("experiments/results/EXP-008")
PRIVATE = Path("../CM52074-EXP008")


def package():
    head = subprocess.check_output(["git", "rev-parse", "HEAD"])
    assert head.startswith(b"4b7bec7")
    tracked = ["experiments/EXPERIMENTS.md", "scripts/TD3.py"]
    files = [Path(f) for f in tracked+["tests/test_exp008.py", "tests/requirements-lock.txt"]]
    files += sorted(Path("experiments").glob("*008.py"))
    files += sorted(f for f in OUT.rglob("*") if f.is_file())
    assert all(OUT/f in files for f in ("README.md", "decisions.csv", "paired.csv", "checks.txt"))
    payload = {p.as_posix(): p.read_bytes() for p in files}
    payload["audit/base.txt"] = head
    payload["audit/tracked.patch"] = subprocess.check_output(["git", "diff", "HEAD", "--", *tracked])
    with ZipFile("EXP-007-independent-review.zip") as z:
        for name in ("audit/private007.sha256", "audit/manifest005.sha256"):
            payload[name] = z.read(name)
    assert len(list(PRIVATE.glob("train/*/completed.json"))) == 6
    assert len(list(PRIVATE.glob("validation/*/completed.json"))) == 30
    private = "".join(f"{digest(p.read_bytes())}  {p.relative_to(PRIVATE).as_posix()}\n"
                      for p in sorted(PRIVATE.rglob("*")) if p.is_file())
    payload["audit/private008.sha256"] = private.encode()
    archive = Path("EXP-008-independent-review.zip")
    with ZipFile(archive, "w", ZIP_DEFLATED) as z:
        for name, data in payload.items():
            z.writestr(name, data)
        z.writestr("audit/files.sha256", "".join(
            f"{digest(data)}  {name}\n" for name, data in payload.items()))
    with ZipFile(archive) as z:
        assert z.testzip() is None
        for line in z.read("audit/files.sha256").decode().splitlines():
            expected, name = line.split("  ")
            assert digest(z.read(name)) == expected
    print(archive, len(payload), "checksums,", len(private.splitlines()), "private hashes",
          digest(archive.read_bytes()))


if __name__ == "__main__":
    package()
