"""Download MVTec AD, MAD-Sim and MAD-Real, check them against data/checksums.sha256, unpack, and count.

Run:  python -m scripts.download_data [--only mvtec_ad mad_sim mad_real] [--record]

* Archives go to data/raw/archives/ (git-ignored). Files already present with the right checksum are kept.
* MVTec AD and MAD-Sim are unpacked into data/raw/mvtec_ad/ and data/raw/mad_sim/.
* MAD-Real is NOT unpacked: it is the final test (Phase 6). Only its archive listing (file names) is read.
* Counts per class / split / defect type are taken from the archive listings and written to
  results/phase0/counts.json (committed); docs/DATASETS.md is generated from that file.
* --record writes missing checksum lines (first download only). Without it, any archive or unpacked
  tree that does not match its pinned SHA-256 makes the script exit 1.

Downloaded archives are untrusted: tar uses the 'data' extraction filter and zip members are checked
to stay inside the target folder, so a crafted archive cannot write outside data/raw/.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import tarfile
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from vdi import datasets as D

CHUNK = 1 << 20
UA = {"User-Agent": "Mozilla/5.0 (dataset download script)"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def tree_digest(root: Path) -> tuple[str, int]:
    """SHA-256 over 'sha256  relative/path' lines of every file under root, sorted by path."""
    lines = []
    for p in sorted(root.rglob("*"), key=lambda q: q.relative_to(root).as_posix()):
        if p.is_file():
            lines.append(f"{sha256_file(p)}  {p.relative_to(root).as_posix()}\n")
    return hashlib.sha256("".join(lines).encode()).hexdigest(), len(lines)


def read_checksums() -> dict[str, str]:
    path = Path(D.CHECKSUMS)
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                digest, name = line.split(maxsplit=1)
                out[name.strip()] = digest
    return out


def write_checksums(entries: dict[str, str]) -> None:
    head = ("# SHA-256 of each downloaded archive, and of each unpacked folder (name ending in '/':\n"
            "# hash of the sorted 'sha256  relative/path' lines of its files). Written by scripts/download_data.py.\n")
    body = "".join(f"{d}  {n}\n" for n, d in sorted(entries.items()))
    Path(D.CHECKSUMS).write_text(head + body, newline="\n")


def _open(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120)


def _gdrive_response(file_id: str):
    """Open a Google Drive download; follow the 'can't scan for viruses' confirmation form if served."""
    resp = _open(D.gdrive_url(file_id))
    if "text/html" not in resp.headers.get("Content-Type", ""):
        return resp
    page = resp.read().decode("utf-8", "replace")
    form = re.search(r'<form[^>]+action="([^"]+)"(.*?)</form>', page, re.S)
    if not form:
        raise RuntimeError(f"Google Drive returned a web page, not the file (id {file_id}). Link may be dead "
                           "or over its download quota; try again later or download it in a browser.")
    fields = dict(re.findall(r'name="([^"]+)"\s+value="([^"]*)"', form.group(2)))
    url = html.unescape(form.group(1)) + "?" + urllib.parse.urlencode(fields)
    resp = _open(url)
    if "text/html" in resp.headers.get("Content-Type", ""):
        raise RuntimeError(f"Google Drive still returned a web page for id {file_id}.")
    return resp


def download(key: str, spec: dict, dest: Path) -> None:
    resp = _gdrive_response(spec["gdrive_id"]) if "gdrive_id" in spec else _open(spec["url"])
    size = int(resp.headers.get("Content-Length") or 0)
    part = dest.with_name(dest.name + ".part")
    done, t0, next_report = 0, time.time(), 0
    with resp, open(part, "wb") as f:
        for block in iter(lambda: resp.read(CHUNK), b""):
            f.write(block)
            done += len(block)
            if done >= next_report:
                pct = f" of {size / 1e9:.2f} GB ({100 * done / size:.0f}%)" if size else ""
                print(f"  {key}: {done / 1e9:.2f} GB{pct}, {done / 1e6 / max(time.time() - t0, 1e-9):.1f} MB/s",
                      flush=True)
                next_report += 250 * CHUNK
    if size and done != size:
        raise RuntimeError(f"{key}: got {done} bytes, expected {size}")
    with open(part, "rb") as f:
        magic = f.read(6)
    expected_magic = b"\xfd7zXZ" if dest.name.endswith(".tar.xz") else b"PK\x03\x04"
    if not magic.startswith(expected_magic):
        raise RuntimeError(f"{key}: downloaded file does not look like {dest.name} (starts with {magic!r})")
    part.replace(dest)


def by_hand(spec: dict, arc: Path, error: Exception) -> str:
    """What to do when a link has moved; the checksum still proves that the right file was found."""
    return (f"FAIL {spec['archive']} could not be downloaded: {error}\n"
            f"     If the link has moved, get {spec['archive']} from the official page {spec['page']},\n"
            f"     save it as {arc.as_posix()} and run this command again: its checksum is checked as usual.")


def listing(archive: Path) -> list[str]:
    """Member file names, read from the archive index only (no file contents are opened)."""
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            return [i.filename for i in z.infolist() if not i.is_dir()]
    with tarfile.open(archive) as t:
        return [m.name for m in t.getmembers() if m.isfile()]


def safe_unpack(archive: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    root = target.resolve()
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                out = (target / info.filename).resolve()
                if not out.is_relative_to(root):
                    raise RuntimeError(f"unsafe path in {archive.name}: {info.filename}")
                if (info.external_attr >> 16) & 0o170000 == 0o120000:
                    raise RuntimeError(f"symlink in {archive.name}: {info.filename}")
            z.extractall(target)
    else:
        with tarfile.open(archive) as t:
            t.extractall(target, filter="data")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="+", choices=list(D.DATASETS), default=list(D.DATASETS))
    ap.add_argument("--record", action="store_true", help="write missing checksum lines (first download)")
    args = ap.parse_args(argv)

    pinned = read_checksums()
    archives = Path(D.ARCHIVE_DIR)
    archives.mkdir(parents=True, exist_ok=True)
    counts_path = Path(D.COUNTS)
    counts = json.loads(counts_path.read_text()) if counts_path.exists() else {}
    bad = []

    for key in args.only:
        spec = D.DATASETS[key]
        arc = archives / spec["archive"]
        want = pinned.get(spec["archive"])
        if arc.exists() and want and sha256_file(arc) == want:
            print(f"OK   {spec['archive']} already present")
        else:
            print(f"Downloading {spec['name']} -> {arc}", flush=True)
            try:
                download(key, spec, arc)
            except (OSError, RuntimeError) as e:  # dead or moved link, quota page, broken connection
                print(by_hand(spec, arc, e))
                bad.append(spec["archive"])
                continue
        got = sha256_file(arc)
        if want is None and args.record:
            pinned[spec["archive"]] = want = got
            print(f"     recorded sha256 {got}")
        status = "OK  " if got == want else "FAIL"
        print(f"{status} {spec['archive']} sha256 {got}")
        if got != want:
            bad.append(spec["archive"])
            continue

        names = listing(arc)
        counts[key] = {"archive": spec["archive"], "archive_bytes": arc.stat().st_size,
                       "archive_files": len(names), "unpacked": spec["unpack"], **D.count_paths(names)}

        if spec["unpack"]:
            target = Path(D.RAW) / key
            if not target.exists() or not any(target.iterdir()):
                print(f"     unpacking into {target} ...", flush=True)
                safe_unpack(arc, target)
            digest, n = tree_digest(target)
            tkey = f"{key}/"
            if tkey not in pinned and args.record:
                pinned[tkey] = digest
            ok = pinned.get(tkey) == digest
            print(f"{'OK  ' if ok else 'FAIL'} {tkey} {n} files, tree sha256 {digest}")
            if not ok:
                bad.append(tkey)

    if args.record:
        write_checksums(pinned)
    counts_path.parent.mkdir(parents=True, exist_ok=True)
    counts_path.write_text(json.dumps(dict(sorted(counts.items())), indent=2) + "\n", newline="\n")
    print(f"Counts written to {counts_path}.")
    print("All files match data/checksums.sha256." if not bad else f"{len(bad)} item(s) do not match: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
