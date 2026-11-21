import os
import shutil
import subprocess
import sys

SANDBOX = os.environ.get("FAKE_SANDBOX", "")
SHELL = os.environ.get("FAKE_SH", shutil.which("sh") or "sh")
HOME = os.path.join(SANDBOX, "home")
APP_HOME = os.path.join(HOME, "files", "home")
STAGE = os.path.join(SANDBOX, "stage")
DONE_MARKERS = {
    "bootstrap.sh": "bootstrap.done",
    "cpu-baseline.sh": "cpu-baseline.done",
    "thermal-run.sh": "thermal.done",
    "vulkan-probe.sh": "vulkan-probe.done",
}


def app_home():
    os.makedirs(APP_HOME, exist_ok=True)
    return APP_HOME


def canned(command):
    stripped = command.strip()
    if stripped == "getprop":
        return (
            "[ro.product.model]: [Xiaomi Pad 8 Pro]\n"
            "[ro.soc.model]: [Qualcomm Snapdragon 8 Elite]\n"
            "[ro.build.version.release]: [15]\n"
            "[ro.build.version.sdk]: [35]\n"
            "[ro.product.cpu.abi]: [arm64-v8a]\n"
        )
    if stripped == "free -m":
        return (
            "              total        used        free      shared  buff/cache   available\n"
            "Mem:        11811        3124        4102          12        4585        8012\n"
        )
    if stripped == "df -h /data":
        return (
            "Filesystem      Size  Used Avail Use% Mounted on\n"
            "/dev/block/dm-9  111G   18G   93G  17% /data\n"
        )
    if "df -h /data" in stripped:
        return (
            "Filesystem      Size  Used Avail Use% Mounted on\n"
            "/dev/block/dm-9  111G   18G   93G  17% /data\n"
            "8\n"
            "              total        used        free      shared  buff/cache   available\n"
            "Mem:        11811        3124        4102          12        4585        8012\n"
        )
    if "dumpsys battery" in stripped:
        return "  level: 80\n  temperature: 318\n  technology: Li-ion\n"
    if "dumpsys SurfaceFlinger" in stripped:
        return "  GLES: Qualcomm, Adreno (TM) 840, OpenGL ES 3.2 V@0710 (0x00008000)\n"
    if "dumpsys activity exit-info" in stripped:
        return "  ApplicationExitInfo #0:\n      reason=4 (LOW_MEMORY)\n      pname=com.termux\n"
    return None


def fake_script_run(script):
    name = os.path.basename(script)
    out_dir = os.path.join(app_home(), ".local", "at2i", "out")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name + ".started"), "w") as handle:
        handle.write("started")
    done = DONE_MARKERS.get(name)
    if done:
        with open(os.path.join(out_dir, done), "w") as handle:
            handle.write("done")
    if name == "cpu-baseline.sh":
        template = os.environ.get("FAKE_DEVICE_PNG")
        if template and os.path.isfile(template):
            shutil.copyfile(template, os.path.join(out_dir, "device-ref.png"))
        with open(os.path.join(out_dir, "device-ref.log"), "w") as handle:
            handle.write("[I] sampling completed, taking 42.00s\n")
            handle.write("[I] generate_image completed in 45.00s\n")
            handle.write("\tMaximum resident set size (kbytes): 1900000\n")
    if name == "thermal-run.sh":
        with open(os.path.join(out_dir, "thermal.log"), "w") as handle:
            for index in range(1, 11):
                handle.write("iteration %d ms 45000\n" % index)
    if name == "bootstrap.sh":
        with open(os.path.join(out_dir, "vulkan-enabled"), "w") as handle:
            handle.write("enabled")
    if name == "vulkan-probe.sh":
        with open(os.path.join(out_dir, "vulkan-devices.log"), "w") as handle:
            handle.write("Vulkan0: Adreno (TM) 840\n")
        with open(os.path.join(out_dir, "vulkan-ref.log"), "w") as handle:
            handle.write("[I] sampling completed, taking 6.00s\n")
            handle.write("[I] generate_image completed in 7.00s\n")
    return out_dir


def run_shell(command):
    if command.startswith("run-as com.termux sh -c '"):
        inner = command[len("run-as com.termux sh -c '"):].rstrip("'")
        app_home()
        answer = canned(inner)
        if answer is not None:
            sys.stdout.write(answer)
            return 0
        if inner.startswith("nohup sh "):
            script = inner.split()[2]
            fake_script_run(script)
            sys.stdout.write("started\n")
            return 0
        env = dict(os.environ)
        env["HOME"] = HOME
        proc = subprocess.run([SHELL, "-c", inner], capture_output=True, cwd=HOME, env=env)
        sys.stdout.write(proc.stdout.decode("utf-8", "replace"))
        sys.stderr.write(proc.stderr.decode("utf-8", "replace"))
        return proc.returncode
    if command.startswith("am start"):
        script = None
        activity = ""
        parts = command.split()
        for index, part in enumerate(parts):
            if part.endswith("RUN_COMMAND_ARGUMENTS") and index + 1 < len(parts):
                script = parts[index + 1]
            if part == "-n" and index + 1 < len(parts):
                activity = parts[index + 1]
        blocked = os.environ.get("FAKE_FAIL_ACTIVITY", "")
        if blocked and activity.endswith(blocked):
            sys.stdout.write("Error: Activity not started, unable to resolve Intent\n")
            return 0
        if script:
            fake_script_run(script)
        sys.stdout.write("Starting: Intent { act=com.termux.app.RUN_COMMAND }\n")
        return 0
    answer = canned(command)
    if answer is not None:
        sys.stdout.write(answer)
        return 0
    if "input keyevent" in command:
        return 0
    sys.stdout.write("unknown command\n")
    return 0


def main(argv):
    if not argv:
        return 1
    if argv[0] == "devices":
        state = os.environ.get("FAKE_DEVICE_STATE", "device")
        sys.stdout.write("List of devices attached\nFAKE123\t%s\n" % state)
        return 0
    if argv[0] == "install":
        sys.stdout.write("Success\n")
        return 0
    if argv[0] == "keygen":
        target = argv[1] if len(argv) > 1 else ""
        if target:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "w") as handle:
                handle.write("fake-key")
        sys.stdout.write("fake-key generated\n")
        return 0
    if argv[0] == "shell":
        command = argv[1] if len(argv) > 1 else ""
        if command.startswith("run-as com.termux sh -c '"):
            inner = command[len("run-as com.termux sh -c '"):].rstrip("'")
            if inner.startswith("cp /data/local/tmp/"):
                source = inner.split()[1]
                target = inner.split()[-1]
                staged = os.path.join(STAGE, os.path.basename(source))
                if not os.path.isfile(staged):
                    sys.stderr.write("cp: %s: No such file or directory\n" % source)
                    return 1
                destination = os.path.join(HOME, target)
                os.makedirs(os.path.dirname(destination), exist_ok=True)
                shutil.copyfile(staged, destination)
                sys.stdout.write("copied\n")
                return 0
            if inner.startswith("rm -f /data/local/tmp/"):
                staged = os.path.join(STAGE, os.path.basename(inner.split()[-1]))
                if os.path.isfile(staged):
                    os.remove(staged)
                return 0
        for marker in ("cat >> ", "cat > "):
            if marker in command and "run-as com.termux" in command:
                start = command.index("'") + 1
                end = command.rindex("'")
                inner = command[start:end]
                relative = inner.split(marker, 1)[1].strip()
                target = os.path.join(HOME, relative)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                data = sys.stdin.buffer.read()
                mode = "ab" if marker == "cat >> " else "wb"
                with open(target, mode) as handle:
                    handle.write(data)
                sys.stdout.write(str(len(data)))
                return 0
        if command.startswith("cp /data/local/tmp/"):
            source = command.split()[1]
            target = command.split()[-1]
            staged = os.path.join(STAGE, os.path.basename(source))
            if not os.path.isfile(staged):
                sys.stderr.write("cp: %s: No such file or directory\n" % source)
                return 1
            destination = os.path.join(HOME, target)
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            shutil.copyfile(staged, destination)
            sys.stdout.write("copied\n")
            return 0
        if command.startswith("rm -f /data/local/tmp/"):
            staged = os.path.join(STAGE, os.path.basename(command.split()[-1]))
            if os.path.isfile(staged):
                os.remove(staged)
            return 0
        if command.startswith("chmod "):
            return 0
        if command.startswith("cp /data/local/tmp/"):
            source = command.split()[1]
            target = command.split()[-1]
            staged = os.path.join(STAGE, os.path.basename(source))
            if not os.path.isfile(staged):
                sys.stderr.write("cp: %s: No such file or directory\n" % source)
                return 1
            destination = os.path.join(HOME, target)
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            shutil.copyfile(staged, destination)
            sys.stdout.write("copied\n")
            return 0
        if command.startswith("rm -f /data/local/tmp/"):
            staged = os.path.join(STAGE, os.path.basename(command.split()[-1]))
            if os.path.isfile(staged):
                os.remove(staged)
            return 0
        if command.startswith("chmod "):
            return 0
        return run_shell(command)
    if argv[0] == "push":
        source = argv[1]
        target = argv[2]
        os.makedirs(STAGE, exist_ok=True)
        shutil.copyfile(source, os.path.join(STAGE, os.path.basename(target)))
        sys.stdout.write("1 file pushed\n")
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
