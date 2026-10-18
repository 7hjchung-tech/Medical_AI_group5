#!/usr/bin/env python
"""Download OCELOT 2023 from Zenodo record 8417503 (CC BY-NC-SA), verify md5, extract.

Usage: python scripts/download_data.py [--out data]
File list + checksums come from https://zenodo.org/api/records/8417503.
"""
import argparse
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

RECORD = "https://zenodo.org/api/records/8417503"


def md5sum(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rec = json.load(urllib.request.urlopen(RECORD, timeout=30))
    for f in rec["files"]:
        name, url, want = f["key"], f["links"]["self"], f["checksum"].split(":", 1)[1]
        dst = out / name
        if not dst.exists() or md5sum(dst) != want:
            print(f"downloading {name} ({f['size'] / 1e6:.0f} MB)")
            urllib.request.urlretrieve(url, dst)
        got = md5sum(dst)
        assert got == want, f"md5 mismatch for {name}: {got} != {want}"
        print(f"md5 OK {name} {got}")
        if name.endswith(".zip"):
            target = out / Path(name).stem
            if not target.exists():
                with zipfile.ZipFile(dst) as z:
                    for m in z.namelist():  # refuse path traversal
                        assert not Path(m).is_absolute() and ".." not in Path(m).parts, m
                    target.mkdir()
                    z.extractall(target)
            print(f"extracted -> {target}")


if __name__ == "__main__":
    main()
