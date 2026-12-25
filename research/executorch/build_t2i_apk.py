import json
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD_TOOLS = Path("/opt/android-sdk/build-tools/35.0.0")
ANDROID_JAR = Path("/opt/android-sdk/platforms/android-35/android.jar")
AAR_DIR = ROOT / "artifacts" / "aar"
APP_SRC = ROOT / "research" / "executorch" / "t2i_apk"
OUT_DIR = ROOT / "artifacts" / "t2i_vk_build"
FINAL_APK = ROOT / "artifacts" / "at2i-vk.apk"


def run(cmd):
    subprocess.run([str(c) for c in cmd], check=True)


def find_ndk_clangxx():
    env_ndk = os.environ.get("ANDROID_NDK_HOME") or os.environ.get("ANDROID_NDK_ROOT") or ""
    candidates = []
    if env_ndk:
        candidates.append(Path(env_ndk))
    ndk_root = Path("/opt/android-sdk/ndk")
    if ndk_root.is_dir():
        candidates.extend(sorted(ndk_root.iterdir(), reverse=True))
    for base in candidates:
        bin_dir = base / "toolchains" / "llvm" / "prebuilt" / "linux-x86_64" / "bin"
        clangxx = bin_dir / "aarch64-linux-android28-clang++"
        readelf = bin_dir / "llvm-readelf"
        if clangxx.is_file():
            return clangxx, (readelf if readelf.is_file() else Path("readelf"))
    raise RuntimeError("Android NDK (aarch64-linux-android28-clang++) not found")


def compile_native_compiler(dst_dir):
    dst_dir.mkdir(parents=True, exist_ok=True)
    clangxx, readelf = find_ndk_clangxx()
    jni_dir = APP_SRC / "jni"
    out_so = dst_dir / "libat2i_compiler.so"
    run([
        clangxx,
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-Wl,-z,max-page-size=16384",
        jni_dir / "at2i_compiler_core.cpp",
        jni_dir / "at2i_compiler_jni.cpp",
        "-lz",
        "-llog",
        "-o",
        out_so,
    ])
    proc = subprocess.run([str(readelf), "-lW", str(out_so)], capture_output=True, text=True, check=True)
    aligns = []
    lines = proc.stdout.splitlines()
    for i, ln in enumerate(lines):
        if ln.strip().startswith("LOAD"):
            parts = ln.strip().split()
            if len(parts) >= 7:
                aligns.append(parts[-1])
            elif i + 1 < len(lines):
                nxt = lines[i + 1].strip().split()
                if nxt:
                    aligns.append(nxt[-1])
    if not aligns or any(a.lower() not in ("0x4000", "0x10000") for a in aligns):
        raise RuntimeError(f"libat2i_compiler.so failed 16KB LOAD alignment check: {aligns}")
    print("NATIVE_SO_OK:", out_so, "BYTES:", out_so.stat().st_size, "ALIGNS:", aligns)


def verify_assets():
    assets = APP_SRC / "assets"
    official = assets / "vk_official_manifest.json"
    if not official.is_file():
        raise RuntimeError(f"Missing official manifest: {official}")
    off_data = json.loads(official.read_text(encoding="utf-8"))
    if len(off_data.get("entries") or []) < 4:
        raise RuntimeError("vk_official_manifest.json must contain all 4 official entries")
    tpl_dir = assets / "templates"
    idx_path = tpl_dir / "templates_index.json"
    if not idx_path.is_file():
        raise RuntimeError(f"Missing templates index: {idx_path}")
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    templates = idx_data.get("templates") or {}
    if not templates:
        raise RuntimeError("templates_index.json is empty")
    for name, meta in templates.items():
        fpath = tpl_dir / meta["file"]
        if not fpath.is_file() or fpath.stat().st_size <= 0:
            raise RuntimeError(f"Missing template file for {name}: {fpath}")
    print("ASSETS_OK: templates=", len(templates))


def extract_so(aar_path, dst_dir):
    dst_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(aar_path, "r") as zf:
        for info in zf.infolist():
            if info.filename.startswith("jni/arm64-v8a/") and info.filename.endswith(".so"):
                out = dst_dir / Path(info.filename).name
                out.write_bytes(zf.read(info.filename))


def build_apk():
    verify_assets()
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)

    fbjni_jar = OUT_DIR / "fbjni-classes.jar"
    with zipfile.ZipFile(AAR_DIR / "deps" / "fbjni-0.7.0.aar", "r") as zf:
        fbjni_jar.write_bytes(zf.read("classes.jar"))
    et_jar = OUT_DIR / "et-classes.jar"
    with zipfile.ZipFile(AAR_DIR / "executorch-android-vulkan-1.7.0.aar", "r") as zf:
        et_jar.write_bytes(zf.read("classes.jar"))
    kotlin_jar = AAR_DIR / "deps" / "kotlin-stdlib-1.9.23.jar"
    nl_jar = AAR_DIR / "deps" / "nativeloader-0.10.5.jar"

    classes_dir = OUT_DIR / "classes"
    classes_dir.mkdir()
    java_files = sorted((APP_SRC / "src").rglob("*.java"))
    cp = os.pathsep.join([str(ANDROID_JAR), str(et_jar), str(fbjni_jar), str(kotlin_jar), str(nl_jar)])
    run(["javac", "-encoding", "UTF-8", "-source", "11", "-target", "11", "-cp", cp, "-d", classes_dir, *java_files])

    manifest_root = ET.parse(APP_SRC / "AndroidManifest.xml").getroot()
    pkg = manifest_root.attrib["package"]
    ns = "{http://schemas.android.com/apk/res/android}"
    for tag in ("activity", "service"):
        for node in manifest_root.findall(f".//{tag}"):
            name = node.attrib[f"{ns}name"]
            fqn = (pkg + name) if name.startswith(".") else name
            cls_file = classes_dir / (fqn.replace(".", "/") + ".class")
            if not cls_file.is_file():
                raise RuntimeError(f"Manifest {tag} {fqn} missing compiled class: {cls_file}")

    dex_dir = OUT_DIR / "dex"
    dex_dir.mkdir()
    class_files = sorted(classes_dir.rglob("*.class"))
    run([
        BUILD_TOOLS / "d8",
        "--min-api", "28",
        "--lib", ANDROID_JAR,
        "--output", dex_dir,
        *class_files,
        et_jar,
        fbjni_jar,
        kotlin_jar,
        nl_jar,
    ])

    unsigned_apk = OUT_DIR / "unsigned.apk"
    run([
        BUILD_TOOLS / "aapt2", "link",
        "-o", unsigned_apk,
        "-I", ANDROID_JAR,
        "--manifest", APP_SRC / "AndroidManifest.xml",
        "-A", APP_SRC / "assets",
    ])

    so_dir = OUT_DIR / "lib" / "arm64-v8a"
    extract_so(AAR_DIR / "executorch-android-vulkan-1.7.0.aar", so_dir)
    extract_so(AAR_DIR / "deps" / "fbjni-0.7.0.aar", so_dir)
    compile_native_compiler(so_dir)

    with zipfile.ZipFile(unsigned_apk, "a") as zf:
        for dex in sorted(dex_dir.glob("classes*.dex")):
            zf.write(dex, dex.name, compress_type=zipfile.ZIP_DEFLATED)
        for so in sorted(so_dir.glob("*.so")):
            zf.write(so, f"lib/arm64-v8a/{so.name}", compress_type=zipfile.ZIP_STORED)

    aligned_apk = OUT_DIR / "aligned.apk"
    run([BUILD_TOOLS / "zipalign", "-P", "16", "-f", "4", unsigned_apk, aligned_apk])

    ks_dir = ROOT / "artifacts" / "keystore"
    ks_path = APP_SRC / "at2i-vk-debug.keystore"
    if not ks_path.exists():
        ks_dir.mkdir(parents=True, exist_ok=True)
        ks_path = ks_dir / "debug.keystore"
    if not ks_path.exists():
        run([
            "keytool", "-genkeypair", "-v",
            "-keystore", ks_path,
            "-alias", "at2ivk",
            "-keyalg", "RSA", "-keysize", "2048", "-validity", "10000",
            "-storepass", "android", "-keypass", "android",
            "-dname", "CN=at2i-vk",
        ])
    if FINAL_APK.exists():
        FINAL_APK.unlink()
    run([
        BUILD_TOOLS / "apksigner", "sign",
        "--v1-signing-enabled", "false",
        "--v2-signing-enabled", "true",
        "--v3-signing-enabled", "true",
        "--ks", ks_path,
        "--ks-pass", "pass:android",
        "--key-pass", "pass:android",
        "--out", FINAL_APK,
        aligned_apk,
    ])
    run([BUILD_TOOLS / "zipalign", "-c", "-P", "16", "4", FINAL_APK])
    run([BUILD_TOOLS / "apksigner", "verify", FINAL_APK])
    print("APK_READY:", FINAL_APK, "BYTES:", FINAL_APK.stat().st_size)


if __name__ == "__main__":
    build_apk()
