"""Package the uncommitted overlay, protocol diff and private input hashes."""
import hashlib
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

OUT = Path("experiments/results/EXP-007")
PRIVATE = Path("../CM52074-EXP007")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def package():
    base = subprocess.check_output(["git", "rev-parse", "HEAD"])
    assert base.startswith(b"1aa2c29")
    tracked = ["experiments/EXPERIMENTS.md", "experiments/financial.py"]
    paths = [Path(f) for f in tracked+["tests/test_exp007.py", "tests/requirements-lock.txt"]]
    paths += sorted(Path("experiments").glob("*007.py"))
    paths += sorted(f for f in OUT.rglob("*") if f.is_file())
    assert all(OUT/n in paths for n in ["README.md", "paired.csv", "critic.csv", "checks.txt"])
    payload = {p.as_posix(): p.read_bytes() for p in paths}
    payload["audit/base.txt"] = base
    payload["audit/tracked.patch"] = subprocess.check_output(["git", "diff", "HEAD", "--", *tracked])
    payload["audit/manifest005.sha256"] = Path("../CM52074-EXP005/MANIFEST.sha256").read_bytes()
    assert len(list(PRIVATE.glob("train/*/completed.json"))) == 15
    assert len(list(PRIVATE.glob("validation/*/completed.json"))) == 75
    private = "".join(f"{digest(p.read_bytes())}  {p.relative_to(PRIVATE).as_posix()}\n"
                      for p in sorted(PRIVATE.rglob("*")) if p.is_file())
    payload["audit/private007.sha256"] = private.encode()
    archive = Path("EXP-007-independent-review.zip")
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
