import re
import subprocess
import sys
import time
from pathlib import Path

ADB = str(Path(__file__).resolve().parents[1] / "tools" / "platform-tools" / "adb.exe")


def adb(*args, timeout=90):
    proc = subprocess.run([ADB] + list(args), capture_output=True, text=True, timeout=timeout)
    return proc.stdout


def dump():
    adb("shell", "uiautomator dump /data/local/tmp/ui.xml")
    ui_xml = Path(__file__).resolve().parents[1] / "artifacts" / "ui.xml"
    adb("pull", "/data/local/tmp/ui.xml", str(ui_xml))
    text = ui_xml.read_text(encoding="utf-8", errors="replace")
    nodes = []
    for node in re.finditer(r"<node ([^>]+?)/?>", text):
        attrs = node.group(1)

        def get(key):
            match = re.search(key + r'="([^"]*)"', attrs)
            return match.group(1) if match else ""

        bounds = get("bounds")
        match = re.match(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", bounds)
        if not match:
            continue
        nodes.append({
            "class": get("class"),
            "text": get("text"),
            "desc": get("content-desc"),
            "box": tuple(int(value) for value in match.groups()),
        })
    return nodes


def find(nodes, needle, kind="text"):
    for node in nodes:
        value = node[kind] if kind == "text" else node["class"]
        if needle in value:
            return node
    return None


def tap(node):
    left, top, right, bottom = node["box"]
    x = (left + right) // 2
    y = (top + bottom) // 2
    adb("shell", "input tap %d %d" % (x, y))
    return x, y


def main():
    prompt = sys.argv[1] if len(sys.argv) > 1 else "a red fox on snow"
    nodes = dump()
    box = find(nodes, "textarea") or find(nodes, "写一句")
    if box is None:
        print("no prompt box found")
        for node in nodes:
            print(node["class"], node["text"][:30], node["box"])
        return 1
    print("prompt box at", box["box"])
    tap(box)
    time.sleep(2)
    adb("shell", "input text '%s'" % prompt.replace(" ", "%s"))
    time.sleep(2)
    nodes = dump()
    button = find(nodes, "出图")
    if button is None:
        print("no generate button found")
        return 1
    print("generate button at", button["box"])
    tap(button)
    print("tapped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
