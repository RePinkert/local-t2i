import argparse
import base64
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RSA_OID = bytes.fromhex("06092a864886f70d010101")


def candidate_stores(browsers):
    for base in browsers:
        root = Path(base) / "User Data"
        if not root.is_dir():
            continue
        for profile in root.iterdir():
            if not profile.is_dir() or not (profile.name == "Default" or profile.name.startswith("Profile ")):
                continue
            indexed = profile / "IndexedDB"
            if not indexed.is_dir():
                continue
            for store in indexed.iterdir():
                if store.is_dir() and store.name.endswith(".indexeddb.leveldb"):
                    yield store


def find_private_keys(data):
    found = []
    index = 0
    while True:
        index = data.find(b"\x30\x82", index)
        if index < 0:
            break
        if index + 4 > len(data):
            break
        length = int.from_bytes(data[index + 2:index + 4], "big")
        end = index + 4 + length
        blob = data[index:end]
        if len(blob) == length + 4 and RSA_OID in blob[:40]:
            found.append(blob)
        index += 2
    return found


def to_pem(blob):
    body = base64.b64encode(blob).decode("ascii")
    lines = [body[index:index + 64] for index in range(0, len(body), 64)]
    return "-----BEGIN PRIVATE KEY-----\n" + "\n".join(lines) + "\n-----END PRIVATE KEY-----\n"


def public_key(pem_path):
    openssl = None
    for candidate in (
        r"C:\Program Files\Git\usr\bin\openssl.exe",
        r"C:\Program Files\Git\mingw64\bin\openssl.exe",
    ):
        if Path(candidate).is_file():
            openssl = candidate
            break
    if openssl is None:
        return ""
    result = subprocess.run(
        [openssl, "rsa", "-in", str(pem_path), "-pubout", "-outform", "DER"],
        capture_output=True,
    )
    if result.returncode != 0:
        return ""
    der = result.stdout
    return base64.b64encode(b"\x00\x00\x00" + len(der).to_bytes(4, "big") + der).decode("ascii")


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "adbhome" / ".android"))
    parser.add_argument("--label", default="Tango@browser")
    args = parser.parse_args(argv)
    browsers = [
        Path.home() / "AppData" / "Local" / "BraveSoftware" / "Brave-Browser",
        Path.home() / "AppData" / "Local" / "Microsoft" / "Edge",
        Path.home() / "AppData" / "Local" / "Google" / "Chrome",
    ]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = []
    unreadable = []
    for store in candidate_stores(browsers):
        for item in sorted(store.iterdir()):
            if not item.is_file():
                continue
            try:
                data = item.read_bytes()
            except OSError:
                unreadable.append("%s\\%s" % (store.name, item.name))
                continue
            for blob in find_private_keys(data):
                keys.append((store.name, item.name, blob))
    for name in unreadable:
        print("skipped unreadable %s" % name)
    if not keys:
        print("no rsa private key found in any browser idb store")
        return 1
    newest = max(keys, key=lambda entry: len(entry[2]))
    store_name, file_name, blob = newest
    pem_path = out / "adbkey"
    pem_path.write_text(to_pem(blob), encoding="ascii", newline="\n")
    pub = public_key(pem_path)
    if pub:
        (out / "adbkey.pub").write_text("%s %s\n" % (pub, args.label), encoding="ascii", newline="\n")
    print("adopted a key from %s\\%s" % (store_name, file_name))
    print("private key: %s (%d bytes der)" % (pem_path, len(blob)))
    print("public key : %s" % (out / "adbkey.pub"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
