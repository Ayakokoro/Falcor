"""Fetch the WDAS density grid for the sunrise scene, using only the Python standard library."""

import argparse
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile
import zlib


OUTPUT = Path(__file__).resolve().parents[2] / "build/sunrise/assets"
URL = "https://assets.disneyanimation.com/wdas_cloud.zip"
ARCHIVE_SIZE = 2968485941
CHUNK = 1024 * 1024


class Member(NamedTuple):
    size: int
    crc: int
    start: int
    end: int


# Inclusive ranges of the raw DEFLATE streams in Disney's July 2018 ZIP.
# Pinning them lets a reader download the quarter grid in one 46.5 MB request.
MEMBERS = {
    "README.txt": Member(1671, 0x9CE250AB, 92, 939),
    "wdas_cloud_quarter.vdb": Member(68366243, 0xC4098098, 2921144724, 2967684055),
    "wdas_cloud_eighth.vdb": Member(10032545, 0x17DD5C84, 2546978890, 2553031297),
}


def valid(path, member):
    if not path.is_file() or path.stat().st_size != member.size:
        return False
    checksum = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK), b""):
            checksum = zlib.crc32(chunk, checksum)
    return checksum == member.crc


def download(member):
    span = f"{member.start}-{member.end}"
    request = Request(URL, headers={"Range": f"bytes={span}", "Accept-Encoding": "identity"})
    with urlopen(request, timeout=120) as response:
        if response.status != 206 or response.headers.get("Content-Range") != f"bytes {span}/{ARCHIVE_SIZE}":
            raise ValueError("The server returned an unexpected ZIP range. Download the archive and use --archive.")
        decoder = zlib.decompressobj(-zlib.MAX_WBITS)
        for chunk in iter(lambda: response.read(CHUNK), b""):
            yield decoder.decompress(chunk)
        if not decoder.eof or decoder.unused_data:
            raise ValueError("Invalid compressed data in the selected ZIP range.")


def extract(archive, name, member):
    if archive is None:
        yield from download(member)
    else:
        with ZipFile(archive) as source, source.open("wdas_cloud/" + name) as stream:
            yield from iter(lambda: stream.read(CHUNK), b"")


def fetch(path, archive):
    member = MEMBERS[path.name]
    if valid(path, member):
        print(f"Verified existing {path}")
        return
    # Publish complete files only, including when retrying a failed download.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    staging = Path(tmp.name)
    try:
        with tmp:
            for data in extract(archive, path.name, member):
                if tmp.tell() + len(data) > member.size:
                    raise ValueError(f"Unexpected size for {path.name}")
                tmp.write(data)
        if not valid(staging, member):
            raise ValueError(f"Size or CRC mismatch for {path.name}")
        staging.replace(path)
        print(f"Verified and saved {path}")
    finally:
        staging.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", choices=("quarter", "eighth"), default="quarter")
    parser.add_argument("--archive", type=Path, help="Read a local wdas_cloud.zip without network access.")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Destination directory for the VDB and license.")
    args = parser.parse_args()
    try:
        for name in ("README.txt", f"wdas_cloud_{args.level}.vdb"):
            fetch(args.output / name, args.archive)
    except (OSError, HTTPException, BadZipFile, KeyError, ValueError, zlib.error) as error:
        parser.exit(1, f"WDAS cloud extraction failed. {error}\n")


if __name__ == "__main__":
    main()
