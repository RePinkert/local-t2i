import os
import shutil
import subprocess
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


def extract_so(aar_path, dst_dir):
    dst_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(aar_path, "r") as zf:
        for info in zf.infolist():
            if info.filename.startswith("jni/arm64-v8a/") and info.filename.endswith(".so"):
                out = dst_dir / Path(info.filename).name
                out.write_bytes(zf.read(info.filename))


def build_apk():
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

    import xml.etree.ElementTree as ET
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

    with zipfile.ZipFile(unsigned_apk, "a") as zf:
        for dex in sorted(dex_dir.glob("classes*.dex")):
            zf.write(dex, dex.name, compress_type=zipfile.ZIP_DEFLATED)
        for so in sorted(so_dir.glob("*.so")):
            zf.write(so, f"lib/arm64-v8a/{so.name}", compress_type=zipfile.ZIP_STORED)

    aligned_apk = OUT_DIR / "aligned.apk"
    run([BUILD_TOOLS / "zipalign", "-P", "16", "-f", "4", unsigned_apk, aligned_apk])

    ks_dir = ROOT / "artifacts" / "keystore"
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
    print("APK_READY:", FINAL_APK, "BYTES:", FINAL_APK.stat().st_size)


if __name__ == "__main__":
    build_apk()
