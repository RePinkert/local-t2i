import struct
import sys
import zipfile
from pathlib import Path


def align_apk(src_path, dst_path):
    src = Path(src_path)
    dst = Path(dst_path)
    with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(dst, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            new_info = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            is_so = info.filename.startswith("lib/") and info.filename.endswith(".so")
            is_arsc = info.filename == "resources.arsc"
            new_info.compress_type = zipfile.ZIP_STORED if (is_so or is_arsc) else info.compress_type
            new_info.external_attr = info.external_attr
            new_info.flag_bits = info.flag_bits & ~0x8
            if new_info.compress_type == zipfile.ZIP_STORED:
                align = 16384 if is_so else 4
                cur = zout.fp.tell()
                name_bytes = info.filename.encode("utf-8")
                hdr_len = 30 + len(name_bytes)
                rem = (cur + hdr_len) % align
                pad = (align - rem) % align
                if pad > 0:
                    if pad < 4:
                        pad += align
                    new_info.extra = struct.pack("<HH", 0xD935, pad - 4) + (b"\x00" * (pad - 4))
            zout.writestr(new_info, data)

    with zipfile.ZipFile(dst, "r") as zchk:
        for info in zchk.infolist():
            if info.filename.startswith("lib/") and info.filename.endswith(".so"):
                if info.compress_type != zipfile.ZIP_STORED:
                    raise RuntimeError(f"{info.filename} is compressed")
                with open(dst, "rb") as fp:
                    fp.seek(info.header_offset)
                    sig, _, _, _, _, _, _, _, _, nlen, elen = struct.unpack("<IHHHHHIIIHH", fp.read(30))
                    if sig != 0x04034B50:
                        raise RuntimeError(f"bad local header for {info.filename}")
                    data_off = info.header_offset + 30 + nlen + elen
                    if data_off % 16384 != 0:
                        raise RuntimeError(f"{info.filename} data offset {data_off} not 16KB aligned")
    print(f"ALIGN_16K_OK: {dst} ({dst.stat().st_size} bytes)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: align_apk_16k.py <in.apk> <out.apk>", file=sys.stderr)
        sys.exit(2)
    align_apk(sys.argv[1], sys.argv[2])
