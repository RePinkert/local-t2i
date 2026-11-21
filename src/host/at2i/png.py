import struct
import zlib
from pathlib import Path

SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _chunks(data):
    offset = 8
    while offset + 8 <= len(data):
        length = struct.unpack(">I", data[offset:offset + 4])[0]
        kind = data[offset + 4:offset + 8]
        payload = data[offset + 8:offset + 8 + length]
        offset += 12 + length
        yield kind, payload


def _paeth(a, b, c):
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _unfilter(raw, width, height, channels):
    stride = width * channels
    out = bytearray()
    previous = bytearray(stride)
    offset = 0
    for _ in range(height):
        filter_type = raw[offset]
        offset += 1
        line = bytearray(raw[offset:offset + stride])
        offset += stride
        if filter_type == 1:
            for index in range(channels, stride):
                line[index] = (line[index] + line[index - channels]) & 0xFF
        elif filter_type == 2:
            for index in range(stride):
                line[index] = (line[index] + previous[index]) & 0xFF
        elif filter_type == 3:
            for index in range(stride):
                left = line[index - channels] if index >= channels else 0
                line[index] = (line[index] + ((left + previous[index]) >> 1)) & 0xFF
        elif filter_type == 4:
            for index in range(stride):
                left = line[index - channels] if index >= channels else 0
                upper_left = previous[index - channels] if index >= channels else 0
                line[index] = (line[index] + _paeth(left, previous[index], upper_left)) & 0xFF
        out += line
        previous = line
    return bytes(out)


def read_rgb(path):
    data = Path(path).read_bytes()
    if not data.startswith(SIGNATURE):
        raise ValueError("not a png: %s" % path)
    header = None
    compressed = bytearray()
    for kind, payload in _chunks(data):
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", payload)
        elif kind == b"IDAT":
            compressed += payload
        elif kind == b"IEND":
            break
    if header is None:
        raise ValueError("png without header: %s" % path)
    width, height, depth, color_type, compression, filter_method, interlace = header
    if depth != 8:
        raise ValueError("only 8 bit png supported: %s" % path)
    if interlace != 0:
        raise ValueError("interlaced png not supported: %s" % path)
    if color_type == 2:
        channels = 3
    elif color_type == 6:
        channels = 4
    elif color_type == 0:
        channels = 1
    else:
        raise ValueError("unsupported png color type %d: %s" % (color_type, path))
    raw = zlib.decompress(bytes(compressed))
    pixels = _unfilter(raw, width, height, channels)
    if channels == 3:
        return width, height, pixels
    if channels == 4:
        rgb = bytearray(width * height * 3)
        for index in range(width * height):
            rgb[index * 3:index * 3 + 3] = pixels[index * 4:index * 4 + 3]
        return width, height, bytes(rgb)
    rgb = bytearray(width * height * 3)
    for index in range(width * height):
        value = pixels[index]
        rgb[index * 3] = value
        rgb[index * 3 + 1] = value
        rgb[index * 3 + 2] = value
    return width, height, bytes(rgb)


def write_rgb(path, width, height, pixels):
    raw = bytearray()
    stride = width * 3
    for row in range(height):
        raw.append(0)
        raw += pixels[row * stride:(row + 1) * stride]

    def chunk(kind, payload):
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    data = (
        SIGNATURE
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + chunk(b"IEND", b"")
    )
    Path(path).write_bytes(data)
    return len(data)