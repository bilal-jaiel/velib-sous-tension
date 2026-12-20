"""Telecharge le jeu fige Velib et verifie son empreinte md5."""
import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://docs.ambroise.cloud/velib/velib-2026-10-08.csv.gz"
MD5 = "02ab1e3fdac10579e4ce93d1540a5dc7"
DEST = Path(__file__).resolve().parents[1] / "data" / "velib-2026-10-08.csv.gz"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    DEST.parent.mkdir(exist_ok=True)
    if not DEST.exists():
        print("Telechargement de", URL)
        urllib.request.urlretrieve(URL, DEST)
    got = md5(DEST)
    if got != MD5:
        sys.exit(f"md5 incorrect : {got} (attendu {MD5})")
    print("md5 verifie :", got)


if __name__ == "__main__":
    main()
