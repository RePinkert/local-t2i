import struct
import sys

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


class Cursor:
    def __init__(self, handle):
        self.handle = handle

    def take(self, size):
        data = self.handle.read(size)
        if len(data) != size:
            raise ValueError("the gguf header ends early")
        return data

    def number(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def text(self):
        length = self.number("<Q")
        return self.take(length).decode("utf-8", "replace")

    def skip_value(self, value_type):
        kind = VALUE_TYPES[value_type][0]
        if kind == "array":
            item_type = self.number("<I")
            count = self.number("<Q")
            for _ in range(count):
                self.skip_value(item_type)
            return
        if kind == "string":
            self.text()
            return
        self.take(VALUE_TYPES[value_type][1])


def counts(path):
    with open(path, "rb") as handle:
        cursor = Cursor(handle)
        if cursor.take(4) != b"GGUF":
            raise ValueError("not a gguf file")
        version = cursor.number("<I")
        tensor_count = cursor.number("<Q")
        kv_count = cursor.number("<Q")
        for _ in range(kv_count):
            cursor.text()
            value_type = cursor.number("<I")
            cursor.skip_value(value_type)
        histogram = {}
        named = {}
        for _ in range(tensor_count):
            name = cursor.text()
            n_dims = cursor.number("<I")
            cursor.take(8 * n_dims)
            tensor_type = cursor.number("<I")
            cursor.take(8)
            label = TYPES.get(tensor_type, str(tensor_type))
            histogram[label] = histogram.get(label, 0) + 1
            named.setdefault(label, []).append(name)
    return version, tensor_count, kv_count, histogram, named


def parse(path):
    version, tensor_count, kv_count, histogram, named = counts(path)
    print("version", version, "tensors", tensor_count, "metadata", kv_count)
    for label in sorted(histogram):
        print("%-8s %5d" % (label, histogram[label]))
    print("--- the f16 tensors ---")
    for name in named.get("F16", [])[:12]:
        print(" ", name)
    print("--- the q4_0 tensors ---")
    for name in named.get("Q4_0", [])[:6]:
        print(" ", name)


def expect(path, spec):
    wanted = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        label, _, count = item.partition(":")
        wanted[label] = int(count)
    _, _, _, histogram, _ = counts(path)
    if histogram != wanted:
        print("tensor type fingerprint mismatch for %s" % path)
        print("got  " + ", ".join("%s:%d" % (k, histogram.get(k, 0)) for k in sorted(set(histogram) | set(wanted))))
        print("want " + ", ".join("%s:%d" % (k, wanted.get(k, 0)) for k in sorted(set(histogram) | set(wanted))))
        return 1
    print("tensor types ok: " + ", ".join("%s:%d" % (k, wanted[k]) for k in sorted(wanted)))
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--expect":
        sys.exit(expect(sys.argv[2], sys.argv[3]))
    parse(sys.argv[1])
