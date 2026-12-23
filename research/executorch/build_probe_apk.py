import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "executorch"))

BUILD_TOOLS = Path("/opt/android-sdk/build-tools/35.0.0")
ANDROID_JAR = Path("/opt/android-sdk/platforms/android-35/android.jar")
AAR_DIR = ROOT / "artifacts" / "aar"
PROBE_SRC = ROOT / "research" / "executorch" / "probe_apk"
OUT_DIR = ROOT / "artifacts" / "probe_build"
FINAL_APK = ROOT / "artifacts" / "et-vk-probe.apk"


def _append_case(assets_dir, cases, name, model, inputs, compile_options=None):
    import torch
    import experiment
    from executorch.exir import to_edge_transform_and_lower
    from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner

    with torch.no_grad():
        ref = model(*inputs)
    if compile_options is not None:
        ep = torch.export.export(model, inputs)
        gm = ep.module()
        if experiment.rewrite_aten_gm(gm):
            ep = torch.export.export(gm, inputs)
        edge = to_edge_transform_and_lower(ep, partitioner=[VulkanPartitioner(compile_options=compile_options)])
        et = edge.to_executorch()
        buf = et.buffer
    else:
        res = experiment.export_and_lower(name, model, inputs)
        buf = res["et_program"].buffer
    pte_name = f"{name}.pte"
    (assets_dir / pte_name).write_bytes(buf)
    in_specs = []
    for idx, t in enumerate(inputs):
        t_cpu = t.detach().cpu().contiguous()
        fn = f"{name}_in_{idx}.bin"
        if t_cpu.dtype == torch.float32:
            raw = t_cpu.numpy().astype("<f4").tobytes()
            dt = "float32"
        elif t_cpu.dtype == torch.float16:
            raw = t_cpu.numpy().astype("<f2").tobytes()
            dt = "float16"
        elif t_cpu.dtype == torch.bool:
            raw = t_cpu.numpy().astype("u1").tobytes()
            dt = "bool"
        else:
            raw = t_cpu.numpy().tobytes()
            dt = str(t_cpu.dtype)
        (assets_dir / fn).write_bytes(raw)
        in_specs.append({"file": fn, "dtype": dt, "shape": [int(d) for d in t_cpu.shape]})
    ref_tuple = ref if isinstance(ref, tuple) else (ref,)
    out_files = []
    for idx, r in enumerate(ref_tuple):
        fn = f"{name}_out_{idx}.bin"
        r_cpu = r.detach().cpu().float().contiguous()
        (assets_dir / fn).write_bytes(r_cpu.numpy().astype("<f4").tobytes())
        out_files.append(fn)
    cases.append({"name": name, "pte": pte_name, "inputs": in_specs, "outputs": out_files})


def export_probe_assets(assets_dir):
    import copy
    import torch
    from torchao.quantization import (
        quantize_,
        IntxWeightOnlyConfig,
        Int8DynamicActivationIntxWeightConfig,
    )
    from torchao.quantization.granularity import PerGroup
    from executorch.backends.vulkan.utils import VkStorageType
    from models import build_proxy_suite

    if assets_dir.exists():
        shutil.rmtree(assets_dir)
    assets_dir.mkdir(parents=True)
    cases = []
    suite = build_proxy_suite()
    for name, model, inputs, _has_heavy in suite:
        _append_case(assets_dir, cases, name, model, inputs)
    for name, model, inputs, _has_heavy in suite:
        if name in ("moss_dit_block", "krea2_dit_block"):
            qm = copy.deepcopy(model).eval()
            quantize_(qm, IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=PerGroup(128)))
            _append_case(assets_dir, cases, f"{name}_q4g128", qm, inputs)
        if name in ("moss_dit_block", "krea2_dit_block", "moss_te_hybrid"):
            qm2 = copy.deepcopy(model).eval()
            quantize_(qm2, Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int4, weight_granularity=PerGroup(128)))
            _append_case(assets_dir, cases, f"{name}_w4a8_g128", qm2, inputs)
        if name == "moss_dit_block":
            _append_case(
                assets_dir,
                cases,
                "moss_dit_block_fp16_buf",
                model,
                inputs,
                compile_options={"force_fp16": True, "storage_type_override": VkStorageType.BUFFER},
            )
    (assets_dir / "manifest.json").write_text(json.dumps({"cases": cases}, indent=2), encoding="utf-8")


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
    assets_root = OUT_DIR / "assets"
    export_probe_assets(assets_root / "probe")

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
    java_src = PROBE_SRC / "src" / "com" / "at2i" / "etprobe" / "MainActivity.java"
    cp = os.pathsep.join([str(ANDROID_JAR), str(et_jar), str(fbjni_jar), str(kotlin_jar), str(nl_jar)])
    run(["javac", "-encoding", "UTF-8", "-source", "11", "-target", "11", "-cp", cp, "-d", classes_dir, java_src])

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
        "--manifest", PROBE_SRC / "AndroidManifest.xml",
        "-A", assets_root,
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
    ks_path = ks_dir / "probe.keystore"
    if not ks_path.exists():
        run([
            "keytool", "-genkeypair", "-v",
            "-keystore", ks_path,
            "-alias", "etprobe",
            "-keyalg", "RSA", "-keysize", "2048", "-validity", "10000",
            "-storepass", "android", "-keypass", "android",
            "-dname", "CN=at2i-etprobe",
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
