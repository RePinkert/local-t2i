import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHADERS = ROOT / "artifacts" / "sd-src" / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders"
GENERATOR = SHADERS / "vulkan-shaders-gen.cpp"
GLSLC = ROOT / "tools" / "apk" / "ndk" / "android-ndk-r29" / "shader-tools" / "windows-x86_64" / "glslc.exe"
TIMEOUT = 90

needs_shaders = pytest.mark.skipif(
    not GENERATOR.is_file(), reason="the vulkan shaders are not checked out"
)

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
    "quant_f32_f16acc": [
        "-DACC_F16=1",
        "-DACC_TYPE=float16_t",
        "-DACC_TYPEV2=f16vec2",
        "-DACC_TYPE_MAX=float16_t(65504.0)",
        "-DACC_TYPE_VEC4=f16vec4",
        "-DFLOAT16=1",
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
    "quant_f32_fixed": [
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
        "-DMULMAT_QUANT_FIXED_TYPE=2u",
    ],
    "quant_f32_dot2": [
        "-DACC_TYPE=float",
        "-DACC_TYPEV2=vec2",
        "-DACC_TYPE_VEC4=vec4",
        "-DDOT2_F16=1",
        "-DFLOAT16=1",
        "-DFLOAT_TYPE=float16_t",
        "-DFLOAT_TYPEV2=f16vec2",
        "-DFLOAT_TYPEV4=f16vec4",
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
    ] + defines
    if "dot2" not in name:
        command.append("-O")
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


@needs_shaders
def test_the_f16_accumulator_variants_keep_the_float16_extension():
    source = GENERATOR.read_text(encoding="utf-8")
    keep = 'quant_defines_f32["FLOAT16"] = "1";'
    erase = source.index('quant_defines_f32.erase("FLOAT16");')
    guard = source.index("if (f16acc)", erase)
    restore = source.index(keep, erase)
    assert erase < guard < restore


@needs_shaders
def test_the_dot2_variant_skips_the_broken_optimizer():
    source = GENERATOR.read_text(encoding="utf-8")
    body = source[source.index("void string_to_spv_func"):source.index("std::map<std::string, std::string> merge_maps")]
    skip = body.index('name.find("_dot2") == std::string::npos')
    opt = body.index('cmd.push_back("-O")')
    assert skip < opt


@needs_shaders
def test_the_quant_type_can_be_pinned_at_compile_time():
    shader = (SHADERS / "mul_mm.comp").read_text(encoding="utf-8")
    assert "#ifdef MULMAT_QUANT_FIXED_TYPE" in shader
    assert "const uint MmTypeA = MULMAT_QUANT_FIXED_TYPE;" in shader
    assert "layout (constant_id = 12) const uint MmTypeA = 0;" in shader


@needs_shaders
def test_the_generator_emits_a_fixed_type_shader_per_quant_type():
    source = GENERATOR.read_text(encoding="utf-8")
    assert '"MULMAT_QUANT_FIXED_TYPE"] = ' in source
    assert '"_quant_f32_" + fixed_type.first' in source
    assert '{"q4_0", "2u"}' in source
    assert '{"q8_0", "8u"}' in source
    assert '{"q4_k", "12u"}' in source
    assert "matmul_id_type == MatMulIdType::NONE" in source


@needs_shaders
def test_the_runtime_prefers_the_fixed_type_shader():
    runtime = (SHADERS.parent / "ggml-vulkan.cpp").read_text(encoding="utf-8")
    assert "fixed_quant_f32_spv" in runtime
    assert runtime.count("fixed_quant_f32_spv(type") == 3
    assert "FIXED_QUANT_SPV(GGML_TYPE_Q4_0, q4_0)" in runtime
    assert "FIXED_QUANT_SPV_FP32(GGML_TYPE_Q8_0, q8_0)" in runtime


@needs_shaders
def test_the_quant_dequant_unpacks_bytes_manually():
    import re
    shaders = SHADERS
    helpers = (shaders / "types.glsl").read_text(encoding="utf-8")
    assert "u8vec4 mm_unpack8(uint bytes)" in helpers
    assert "i8vec4 mm_unpack8(int bytes)" in helpers
    offenders = []
    for path in sorted(list(shaders.glob("*.glsl")) + list(shaders.glob("*.comp"))):
        source = path.read_text(encoding="utf-8")
        if re.findall(r"(?<!mm_)unpack8\(", source):
            offenders.append(path.name)
    assert offenders == []


@needs_shaders
def test_the_generator_drains_stderr_without_deadlocking():
    source = GENERATOR.read_text(encoding="utf-8")
    body = source[source.index("int execute_command"):source.index("std::map<std::string, std::string> merge_maps")]
    assert "std::thread stderr_reader" in body
    assert body.index("std::thread stderr_reader") < body.index("ReadFile(stdout_read")


@pytest.mark.skipif(not GENERATOR.is_file(), reason="the vulkan shaders are not checked out")
def test_the_compiled_defines_are_the_ones_the_generator_emits():
    source = GENERATOR.read_text(encoding="utf-8")
    skipped = {"ACC_TYPE", "ACC_TYPEV2", "ACC_TYPE_VEC4", "D_TYPE", "DD_TYPE", "MULMAT_QUANT_FIXED_TYPE"}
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
    assert b'quant_defines_f32["FLOAT16"] = "1"' in patch
    assert b"std::thread stderr_reader" in patch
    assert b"MULMAT_QUANT_FIXED_TYPE" in patch
    assert b"fixed_quant_f32_spv" in patch
    assert b"mm_unpack8" in patch


def test_the_vulkan_build_kills_the_leftover_compilers_first():
    script = (ROOT / "scripts" / "build-android-vulkan.ps1").read_text(encoding="utf-8")
    assert "glslc|vulkan-shaders-gen" in script
    assert "Stop-Process" in script


def test_the_vulkan_build_puts_the_spirv_headers_on_the_include_path():
    script = (ROOT / "scripts" / "build-android-vulkan.ps1").read_text(encoding="utf-8")
    assert "spirv-headers" in script
    assert "spirv.hpp" in script
    assert "Vulkan_INCLUDE_DIR" in script
    assert ");$spirvInclude" in script


@needs_shaders
def test_the_iq_xxs_dequant_shaders_pack_bytes_manually():
    for name in ("dequant_iq2_xxs.comp", "dequant_iq3_xxs.comp"):
        source = (SHADERS / name).read_text(encoding="utf-8")
        assert "pack32(u8vec4(" not in source, name


@needs_shaders
def test_the_qualcomm_runtime_chunks_large_matmuls_and_caps_submissions():
    runtime = (SHADERS.parent / "ggml-vulkan.cpp").read_text(encoding="utf-8")
    assert "qcom_chunk_flops" in runtime
    assert "GGML_VK_MAX_FLOPS_PER_SUBMIT" in runtime
