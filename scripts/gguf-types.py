import struct
import sys
import urllib.request

TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 4: "Q4_2", 5: "Q4_3",
    6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
    12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
    17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
    22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64",
    28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0",
    36: "MXFP4",
}

VALUE_TYPES = {
    0: ("uint8", 1), 1: ("int8", 1), 2: ("uint16", 2), 3: ("int16", 2),
    4: ("uint32", 4), 5: ("int32", 4), 6: ("float32", 4), 7: ("bool", 1),
    8: ("string", 0), 9: ("array", 0), 10: ("uint64", 8), 11: ("int64", 8),
    12: ("float64", 8),
}


def read_string(data, offset):
    length = struct.unpack_from("<Q", data, offset)[0]
    offset += 8
    value = data[offset:offset + length].decode("utf-8", "replace")
    return value, offset + length


def skip_value(data, offset, value_type):
    kind = VALUE_TYPES[value_type][0]
    if kind == "array":
        item_type = struct.unpack_from("<I", data, offset)[0]
        count = struct.unpack_from("<Q", data, offset + 4)[0]
        offset += 12
        for _ in range(count):
            offset = skip_value(data, offset, item_type)
        return offset
    if kind == "string":
        _, offset = read_string(data, offset)
        return offset
    size = VALUE_TYPES[value_type][1]
    return offset + size


def parse(path):
    data = open(path, "rb").read()
    if data[:4] != b"GGUF":
        raise SystemExit("not a gguf file")
    version, = struct.unpack_from("<I", data, 4)
    tensor_count, kv_count = struct.unpack_from("<QQ", data, 8)
    offset = 24
    for _ in range(kv_count):
        _, offset = read_string(data, offset)
        value_type = struct.unpack_from("<I", data, offset)[0]
        offset += 4
        offset = skip_value(data, offset, value_type)
    counts = {}
    named = {}
    for _ in range(tensor_count):
        name, offset = read_string(data, offset)
        n_dims = struct.unpack_from("<I", data, offset)[0]
        offset += 4 + 8 * n_dims
        tensor_type = struct.unpack_from("<I", data, offset)[0]
        offset += 12
        label = TYPES.get(tensor_type, str(tensor_type))
        counts[label] = counts.get(label, 0) + 1
        named.setdefault(label, []).append(name)
    print("version", version, "tensors", tensor_count, "metadata", kv_count)
    for label in sorted(counts):
        print("%-8s %5d" % (label, counts[label]))
    print("--- the f16 tensors ---")
    for name in named.get("F16", [])[:12]:
        print(" ", name)
    print("--- the q4_0 tensors ---")
    for name in named.get("Q4_0", [])[:6]:
        print(" ", name)


if __name__ == "__main__":
    parse(sys.argv[1])
