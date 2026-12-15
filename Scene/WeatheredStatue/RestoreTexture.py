"""Restore the optional 16K texture for Statue.pyscene from Artec 3D's archive.

    python -B Scene/WeatheredStatue/RestoreTexture.py
    python -B Scene/WeatheredStatue/RestoreTexture.py --zip path/to/statue.zip
    python -B Scene/WeatheredStatue/RestoreTexture.py --download

The three constant-material scenes need no texture. Statue by Artec 3D,
https://www.artec3d.com/3d-models/statue . See license.txt for attribution.
"""

import argparse
import hashlib
from pathlib import Path
import tempfile
import urllib.request
import zipfile


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "build/WeatheredStatue/Artec/statue.zip"
TEXTURE = HERE / "Statue_1.png"
URL = ("https://prod-cdn.artec3d.com/content-hub-3dmodels/statue.zip"
       "?VersionId=hz8RChqFead0iYaSep5MQEJ94akzFP_E")
ARCHIVE_SHA256 = "82d22023f9813585fae00da7b3aadbb3e32b435abfaa27be275edfaa99063707"
TEXTURE_SHA256 = "2b0fddeb0c6dd0e585d35b2f5eeb8e09a867527281faa9e4766f55cbc844be98"
ARCHIVE_BYTES = 221981386
TEXTURE_BYTES = 202026178


def checksum(stream, output=None, limit=None):
    digest = hashlib.sha256()
    size = 0
    while block := stream.read(1024 * 1024):
        size += len(block)
        if limit is not None and size > limit:
            raise ValueError("Unexpected file size")
        digest.update(block)
        if output is not None:
            output.write(block)
    return digest.hexdigest()


def valid(path, size, expected):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as src:
        return checksum(src) == expected


def install(stream, path, size, expected):
    # Keep the previous file intact until the replacement has been verified.
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        with staged.open("xb") as dst:
            if checksum(stream, dst, size) != expected:
                raise ValueError(f"SHA-256 mismatch for {path.name}")
        staged.replace(path)


def restore(archive, download=False):
    if valid(TEXTURE, TEXTURE_BYTES, TEXTURE_SHA256):
        print(f"Verified {TEXTURE}")
        return
    if download and not valid(archive, ARCHIVE_BYTES, ARCHIVE_SHA256):
        print(f"Downloading Statue by Artec 3D to {archive}", flush=True)
        request = urllib.request.Request(URL, headers={"User-Agent": "Falcor WeatheredStatue/1.0"})
        with urllib.request.urlopen(request, timeout=90) as response:
            install(response, archive, ARCHIVE_BYTES, ARCHIVE_SHA256)
    if not archive.is_file():
        raise FileNotFoundError(f"Missing {archive}. Supply --zip PATH or use --download.")
    with zipfile.ZipFile(archive) as src:
        member = src.getinfo("Statue/Statue_1.png")
        if member.file_size != TEXTURE_BYTES:
            raise ValueError("Unexpected size for Statue/Statue_1.png")
        with src.open(member) as png:
            install(png, TEXTURE, TEXTURE_BYTES, TEXTURE_SHA256)
    print(f"Restored and verified {TEXTURE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--zip", type=Path, default=ARCHIVE, help="Read a local Artec Statue ZIP archive.")
    source.add_argument("--download", action="store_true", help="Allow downloading the official archive if needed.")
    args = parser.parse_args()
    try:
        restore(args.zip, args.download)
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as error:
        parser.error(str(error))
