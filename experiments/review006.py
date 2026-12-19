"""Package uncommitted EXP-006 review material without raw private inputs."""
import hashlib
import subprocess
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

OUT = Path("experiments/results/EXP-006")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def package():
    files = [Path("experiments/EXPERIMENTS.md"), Path("tests/test_delay006.py"),
             Path("tests/requirements-lock.txt")]
    files += sorted(Path("experiments").glob("*006.py"))
    files += sorted(p for p in OUT.rglob("*") if p.is_file())
    assert (OUT/"comparison.csv") in files and (OUT/"README.md") in files
    payload = {f.as_posix(): f.read_bytes() for f in files}
    base = subprocess.check_output(["git", "rev-parse", "HEAD"])
    assert base.startswith(b"a4014b2")
    payload["audit/base.txt"] = base
    payload["audit/protocol.patch"] = subprocess.check_output(
        ["git", "diff", "HEAD", "--", "experiments/EXPERIMENTS.md"])
    for n in ["003", "005"]:
        with ZipFile(f"../CM52074-EXP{n}/EXP-{n}-independent-review.zip") as z:
            payload[f"audit/private{n}.sha256"] = z.read("audit/private.sha256")
    payload["audit/manifest005.sha256"] = Path("../CM52074-EXP005/MANIFEST.sha256").read_bytes()
    path = Path("EXP-006-independent-review.zip")
    with ZipFile(path, "w", ZIP_DEFLATED) as z:
        for name, data in payload.items():
            z.writestr(name, data)
        z.writestr("audit/files.sha256", "".join(
            f"{digest(v)}  {k}\n" for k, v in payload.items()))
    with ZipFile(path) as z:
        assert z.testzip() is None
        for line in z.read("audit/files.sha256").decode().splitlines():
            expected, name = line.split("  ")
            assert digest(z.read(name)) == expected
    print(path, len(payload), digest(path.read_bytes()))


if __name__ == "__main__":
    package()
