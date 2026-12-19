"""Verify prior inputs without reading the reserved market rows."""
import hashlib
from pathlib import Path
from zipfile import ZipFile


def verify():
    for n in ("003", "005"):
        root = Path("../CM52074-EXP" + n)
        seen = {}

        def check(lines, archive=None):
            for line in lines:
                expected, name = line.split(maxsplit=1)
                name = name.lstrip("*")
                assert "ohlcv" not in name and ".." not in name
                if archive:
                    digest = hashlib.sha256(archive.read(name)).hexdigest()
                else:
                    if name not in seen:
                        seen[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
                    digest = seen[name]
                assert digest == expected, name
            print(n, len(lines), "verified")

        with ZipFile(root / f"EXP-{n}-independent-review.zip") as z:
            for kind in ("private", "files"):
                check(z.read(f"audit/{kind}.sha256").decode().splitlines(), z if kind == "files" else None)
        if n == "005":
            check((root / "MANIFEST.sha256").read_text().splitlines())


if __name__ == "__main__":
    verify()
