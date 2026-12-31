import struct
import sys
import zipfile
from pathlib import Path


def is_native_lib(name):
    return name.startswith("lib/") and name.endswith(".so")


def data_offset(apk_path, info):
    with open(apk_path, "rb") as fp:
        fp.seek(info.header_offset)
        header = fp.read(30)
    if len(header) != 30:
        raise RuntimeError(f"truncated local header for {info.filename}")
    sig, _, _, _, _, _, _, _, _, nlen, elen = struct.unpack("<IHHHHHIIIHH", header)
    if sig != 0x04034B50:
        raise RuntimeError(f"bad local header for {info.filename}")
    return info.header_offset + 30 + nlen + elen


def align_apk(src_path, dst_path):
    src = Path(src_path)
    dst = Path(dst_path)
    with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(dst, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            new_info = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            is_so = is_native_lib(info.filename)
            is_arsc = info.filename == "resources.arsc"
            new_info.compress_type = info.compress_type
            if is_arsc:
                new_info.compress_type = zipfile.ZIP_STORED
            elif is_so:
                if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                    new_info.compress_type = zipfile.ZIP_DEFLATED
            new_info.external_attr = info.external_attr
            new_info.internal_attr = info.internal_attr
            new_info.create_system = info.create_system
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
        broken = zchk.testzip()
        if broken is not None:
            raise RuntimeError(f"zip integrity check failed at {broken}")
        for info in zchk.infolist():
            if info.filename == "resources.arsc":
                if info.compress_type != zipfile.ZIP_STORED:
                    raise RuntimeError("resources.arsc is compressed")
                offset = data_offset(dst, info)
                if offset % 4 != 0:
                    raise RuntimeError(f"resources.arsc data offset {offset} not 4-byte aligned")
            elif is_native_lib(info.filename):
                if info.compress_type == zipfile.ZIP_STORED:
                    offset = data_offset(dst, info)
                    if offset % 16384 != 0:
                        raise RuntimeError(f"{info.filename} data offset {offset} not 16KB aligned")
                elif info.compress_type != zipfile.ZIP_DEFLATED:
                    raise RuntimeError(f"{info.filename} has unsupported compression {info.compress_type}")
    print(f"ALIGN_16K_OK: {dst} ({dst.stat().st_size} bytes)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: align_apk_16k.py <in.apk> <out.apk>", file=sys.stderr)
        sys.exit(2)
    align_apk(sys.argv[1], sys.argv[2])
