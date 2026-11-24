import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHADERS = ROOT / "artifacts" / "sd-src" / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders"
GENERATOR = SHADERS / "vulkan-shaders-gen.cpp"
GLSLC = ROOT / "tools" / "apk" / "ndk" / "android-ndk-r29" / "shader-tools" / "windows-x86_64" / "glslc.exe"
TIMEOUT = 90

DEFINES = {
    "quant_f16": [
        "-DACC_TYPE=float",
        "-DACC_TYPEV2=vec2",
        "-DACC_TYPE_VEC4=vec4",
        "-DFLOAT16=1",
        "-DFLOAT_TYPE=float16_t",
        "-DFLOAT_TYPEV2=f16vec2",
        "-DFLOAT_TYPEV4=f16vec4",
        "-DFLOAT_TYPEV8=f16vec8",
        "-DLOAD_VEC_A=8",
        "-DLOAD_VEC_B=4",
        "-DB_TYPE=f16vec4",
        "-DB_TYPEV4=f16vec4",
        "-DB_TYPE_SCALAR=float16_t",
        "-DD_TYPE=float",
        "-DMULMAT_QUANT=1",
    ],
    "quant_f32": [
        "-DACC_TYPE=float",
        "-DACC_TYPEV2=vec2",
        "-DACC_TYPE_VEC4=vec4",
        "-DFLOAT_TYPE=float",
        "-DFLOAT_TYPEV2=vec2",
        "-DFLOAT_TYPEV4=vec4",
        "-DFLOAT_TYPEV8=f16vec8",
        "-DLOAD_VEC_A=4",
        "-DLOAD_VEC_B=4",
        "-DB_TYPE=vec4",
        "-DB_TYPEV4=vec4",
        "-DB_TYPE_SCALAR=float",
        "-DD_TYPE=float",
        "-DMULMAT_QUANT=1",
    ],
}


def compile_variant(name, defines, out):
    command = [
        str(GLSLC),
        "-fshader-stage=compute",
        "--target-env=vulkan1.2",
        str(SHADERS / "mul_mm.comp"),
        "-o",
        str(out),
        "-O",
    ] + defines
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        pytest.fail(
            "glslc did not finish in "
            + str(TIMEOUT)
            + " s on the "
            + name
            + " variant; it was given: "
            + " ".join(command)
        )
    assert done.returncode == 0, "glslc failed on " + name + ": " + done.stderr + "\n" + " ".join(command)
    assert out.is_file(), "glslc wrote no output for " + name
    return out.stat().st_size


@pytest.mark.skipif(not GLSLC.is_file(), reason="the ndk shader tools are not on this machine")
@pytest.mark.skipif(not (SHADERS / "mul_mm.comp").is_file(), reason="the vulkan shaders are not checked out")
def test_the_quantized_matmul_shader_compiles_in_bounded_time():
    out = ROOT / "artifacts" / "tmp" / "shader-check"
    out.mkdir(parents=True, exist_ok=True)
    for name, defines in DEFINES.items():
        assert compile_variant(name, defines, out / (name + ".spv")) > 0


@pytest.mark.skipif(not GENERATOR.is_file(), reason="the vulkan shaders are not checked out")
def test_the_generator_pins_the_types_of_the_quantized_shader():
    source = GENERATOR.read_text(encoding="utf-8")
    assert '"LOAD_VEC_B"] = "4"' in source
    assert '"B_TYPE"] = "f16vec4"' in source
    assert '"B_TYPE"] = "vec4"' in source
    assert '"FLOAT16"] = "1"' in source
    assert 'quant_defines_f32.erase("FLOAT16")' in source
    assert '"FLOAT_TYPE"] = "float"' in source
    assert '"FLOAT_TYPE"] = "float16_t"' in source
    assert source.count('"B_TYPE"] = "vec4"') == 1
    assert source.count('"B_TYPE"] = "f16vec4"') == 1


@pytest.mark.skipif(not GENERATOR.is_file(), reason="the vulkan shaders are not checked out")
def test_the_compiled_defines_are_the_ones_the_generator_emits():
    source = GENERATOR.read_text(encoding="utf-8")
    skipped = {"ACC_TYPE", "ACC_TYPEV2", "ACC_TYPE_VEC4", "D_TYPE", "DD_TYPE"}
    for defines in DEFINES.values():
        for define in defines:
            key, value = define[2:].split("=", 1)
            if key in skipped:
                continue
            assert '"' + key + '"] = "' + value + '"' in source, key + " " + value


def test_the_patch_carries_the_generator_fix():
    patch = (ROOT / "scripts" / "patches" / "0001-vulkan-quantized-matmul-on-this-gpu.patch").read_bytes()
    assert b"vulkan-shaders-gen.cpp" in patch
    assert b"quant_defines_f32" in patch
    assert b"quant_defines_f16" in patch
    assert b'quant_defines_f32.erase("FLOAT16")' in patch


def test_the_vulkan_build_kills_the_leftover_compilers_first():
    script = (ROOT / "scripts" / "build-android-vulkan.ps1").read_text(encoding="utf-8")
    assert "glslc|vulkan-shaders-gen" in script
    assert "Stop-Process" in script
