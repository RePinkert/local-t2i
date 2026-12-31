import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
JNI = ROOT / "src" / "apk" / "node" / "jni"


def _strip_cpp_strings(text):
    return re.sub(r'"(?:\\.|[^"\\])*"', '""', text)


def _sim_fast_dit_attn(q, k, v, hw, qkt_range=16.0, pv_range=3.0, global_v=False):
    mq, hd = q.shape
    sk = k.shape[0]
    n_img_tiles = (hw + 2879) // 2880
    kt_img = min(2880, ((hw + n_img_tiles - 1) // n_img_tiles + 63) & ~63)
    ranges = [(t * kt_img, min(hw, (t + 1) * kt_img)) for t in range(n_img_tiles)]
    if sk > hw and not global_v:
        ranges.append((hw, sk))
    elif sk > hw and global_v:
        ranges[-1] = (ranges[-1][0], sk)

    q_sc = np.maximum(np.abs(q).max(axis=1, keepdims=True), 1e-8) / 127.0
    q_i8 = np.clip(np.rint(q / q_sc), -127, 127).astype(np.int32)
    k_sc = np.maximum(np.abs(k).max(axis=1, keepdims=True), 1e-8) / 127.0
    k_i8 = np.clip(np.rint(k / k_sc), -127, 127).astype(np.int32)
    v_glob_sc = np.maximum(np.abs(v).max(axis=0), 1e-8) / 127.0

    score_mul = (qkt_range * 127.0) / np.sqrt(hd)
    rmax = np.full(mq, -1e30, dtype=np.float64)
    rsum = np.zeros(mq, dtype=np.float64)
    o_acc = np.zeros((mq, hd), dtype=np.float64)
    qkt_clips = 0
    qkt_tot = 0
    pv_clips = 0
    pv_tot = 0
    min_qsum = 10**9

    for k0, k1 in ranges:
        length = k1 - k0
        vt = v[k0:k1]
        v_sc = v_glob_sc if global_v else (np.maximum(np.abs(vt).max(axis=0), 1e-8) / 127.0)
        v_u8 = np.clip(np.rint(vt / v_sc), -127, 127).astype(np.int32) + 128

        d_acc = (q_i8 @ k_i8[k0:k1].T).astype(np.float64)
        s_i8 = np.clip(np.rint(d_acc / (127.0 * qkt_range)), -128, 127).astype(np.int32)
        qkt_clips += int(np.sum(np.abs(s_i8) >= 126))
        qkt_tot += s_i8.size

        logits = s_i8 * (q_sc * score_mul) * k_sc[k0:k1].T
        lm = logits.max(axis=1)
        diff_l = logits - lm[:, None]
        e_t = np.where(diff_l < -16.0, 0.0, np.exp(np.maximum(diff_l, -16.0)))
        s_t = e_t.sum(axis=1)
        rsc = np.maximum(1.0, s_t * 0.25)
        qf = 255.0 / rsc

        e_h = e_t.astype(np.float16).astype(np.float64)
        p_u8 = np.clip(np.rint(np.maximum(e_h * qf[:, None], 0.0)), 0.0, 255.0).astype(np.int32)
        qsum = p_u8.sum(axis=1)
        min_qsum = min(min_qsum, int(qsum.min()))

        r_o = (p_u8 / 255.0) @ ((v_u8 - 128) / 127.0)
        o_u8 = np.clip(np.rint(r_o / (pv_range / 127.0)) + 128, 0, 255).astype(np.int32)
        pv_clips += int(np.sum(np.abs(o_u8 - 128) >= 126))
        pv_tot += o_u8.size

        nm = np.maximum(rmax, lm)
        a = np.where(rmax <= -1e29, 0.0, np.exp(rmax - nm))
        b = np.exp(lm - nm)
        rsum = rsum * a + s_t * b
        rmax = nm
        o_acc = o_acc * a[:, None] + (o_u8 - 128) * (b * rsc * pv_range)[:, None] * v_sc[None, :]

    out = o_acc / np.maximum(rsum[:, None], 1e-12)
    return out, 100.0 * qkt_clips / qkt_tot, 100.0 * pv_clips / pv_tot, min_qsum


def _ref_fp32_attn(q, k, v):
    logits = (q @ k.T) / np.sqrt(q.shape[1])
    logits = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return (e / e.sum(axis=1, keepdims=True)) @ v


def _attention_case():
    rng = np.random.default_rng(123)
    hw = 8160
    sk = 8544
    hd = 128

    k = rng.standard_normal((sk, hd)).astype(np.float32)
    k = k / np.sqrt((k**2).mean(axis=1, keepdims=True) + 1e-6) * 1.65

    q_sharp = rng.standard_normal((32, hd)).astype(np.float32)
    q_sharp = q_sharp / np.sqrt((q_sharp**2).mean(axis=1, keepdims=True) + 1e-6) * 1.65
    for i in range(32):
        k[i] = q_sharp[i] * 1.05 + rng.standard_normal(hd).astype(np.float32) * 0.08

    v = rng.standard_normal((sk, hd)).astype(np.float32) * 1.5
    v[:32, :32] += 4.5
    v[hw, :] = rng.choice([-1.0, 1.0], size=hd) * 23472.0
    return q_sharp, k, v, hw


def test_fast_dit_owned_cpp_has_zero_comments():
    for name in (
        "at2i_fast_dit.cpp",
        "at2i_fast_dit.hpp",
        "at2i_fast_dit_jni.cpp",
        "at2i_compiler_core.cpp",
    ):
        txt = _strip_cpp_strings((JNI / name).read_text(encoding="utf-8"))
        assert "//" not in txt, name
        assert "/*" not in txt, name


def test_fast_dit_cpp_numerical_and_a1_perf_contracts():
    cpp = (JNI / "at2i_fast_dit.cpp").read_text(encoding="utf-8")
    comp = (JNI / "at2i_compiler_core.cpp").read_text(encoding="utf-8")

    assert "kQktOutRange = 16.0f" in cpp
    assert "kPvOutRange = 3.0f" in cpp
    assert "kPvTargetSum" not in cpp
    assert "rsc = std::max(1.0f, s * 0.25f);" in cpp
    assert "lt_q = s;" in cpp
    assert "16.0f / 127.0f" not in cpp
    assert "qkt_clip_pct" in cpp and "pv_clip_pct" in cpp
    assert "v_sc_img" in cpp and "v_sc_txt" in cpp
    assert "kt_img" in cpp and "kt_txt" in cpp
    assert "struct FcComp" in cpp
    assert "struct FcDoubleSlot" in cpp
    assert "struct PipeSync" in cpp
    assert "struct ThreadPool" in cpp
    assert "fc_txt_3k" not in cpp
    assert "probe_zero_copy" not in cpp
    assert "FileFdOffset" not in cpp and "FileFdDirect" not in cpp
    assert "w_qkv" in cpp and "w_o" in cpp and "w_up" in cpp and "w_dn" in cpp
    assert "prepare_weights" not in cpp
    assert "struct WExecEntry" in cpp
    assert "std::thread weight_thread" in cpp
    assert "copy_weight_job" in cpp
    assert "npu_q[owner]" in cpp
    assert "npu_q[tid]" not in cpp
    assert "g_spare_ctx" in cpp
    jni = (JNI / "at2i_fast_dit_jni.cpp").read_text(encoding="utf-8")
    assert "nativePrepare" in jni
    native = (ROOT / "src" / "apk" / "node" / "com" / "at2i" / "node" / "vk" / "NativeFastDit.java").read_text(encoding="utf-8")
    assert "nativePrepare" in native
    pipeline = (ROOT / "src" / "apk" / "node" / "com" / "at2i" / "node" / "vk" / "VkPipeline.java").read_text(encoding="utf-8")
    assert "startFastDitPrepare" in pipeline
    assert "acquireFastDitModules" in pipeline
    assert "HALF_TABLE" in pipeline
    assert "rmsnorm_mod_f32_to_i8_chunk" in cpp
    assert "moss_situ_quant_half_chunk_i8_row" in cpp
    assert "chunk_h0" in cpp and "chunk_cv" in cpp
    assert "fast_dit_prepare" in cpp
    assert "compute_pass_shapes" in cpp
    assert "transpose_8x8_u8_neon" in cpp
    assert "nan_cnt_atomic" in cpp
    assert "find_mtk_npu" in cpp

    assert '"AT2W8V02"' in comp
    assert "kW8Align = 16384ULL" in comp
    assert "if (rank == 1)" in comp
    assert '"AT2W8V02"' in cpp and '"AT2W8V01"' in cpp


def test_w8_v2_layout_offsets_are_page_aligned():
    dim = 3072
    ffn = 8192
    hd = 128
    align = 16384
    align_up = lambda v: (v + align - 1) & ~(align - 1)
    meta_end = 4 * (dim + dim + hd + hd + 4 * dim + 2 * ffn + dim)
    cur = align_up(meta_end)
    offs = []
    sizes = [
        dim * dim,
        dim * dim,
        dim * dim,
        dim * dim,
        2 * ffn * dim,
        dim * (ffn // 2),
        dim * (ffn // 2),
    ]
    for sz in sizes:
        offs.append(cur)
        cur = align_up(cur + sz)
    layer_stride = cur
    assert layer_stride % 4096 == 0
    assert layer_stride % 16384 == 0
    for off in offs:
        assert off % 4096 == 0
        assert off % 16384 == 0
    up_slice = 4096 * dim
    for sl in range(4):
        assert (offs[4] + sl * up_slice) % 16384 == 0


def test_sharp_attention_accuracy_and_text_v_outlier_isolation():
    q_sharp, k, v, hw = _attention_case()
    ref = _ref_fp32_attn(q_sharp, k, v)
    out, qkt_c, pv_c, min_qs = _sim_fast_dit_attn(q_sharp, k, v, hw)
    cos = float(np.sum(out * ref) / (np.linalg.norm(out) * np.linalg.norm(ref)))
    rel = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
    assert qkt_c < 0.05
    assert pv_c == 0.0
    assert min_qs >= 128
    assert cos > 0.999
    assert rel < 0.03

    out_gv, _, _, _ = _sim_fast_dit_attn(q_sharp, k, v, hw, global_v=True)
    rel_gv = float(np.linalg.norm(out_gv - ref) / np.linalg.norm(ref))
    assert rel_gv > 0.5


def test_linear_unified_rows_preserve_per_row_quantization_semantics():
    rng = np.random.default_rng(11)
    s = 8544
    m_img = 2176
    d = 3072
    n_chunks = (s + m_img - 1) // m_img
    s_pad = n_chunks * m_img
    x = rng.standard_normal((s, d)).astype(np.float32) * 0.7
    y_img = np.zeros((s_pad, d), dtype=np.float32)
    sx_img = np.ones(s_pad, dtype=np.float32)
    y_q = np.zeros((s_pad, d), dtype=np.int32)

    for r in range(s):
        v = x[r]
        mx = max(float(np.max(np.abs(v))), 1e-8)
        sx_img[r] = mx / 127.0
        y_q[r] = np.clip(np.rint(v / sx_img[r]), -127, 127).astype(np.int32)

    w = rng.standard_normal((d, d)).astype(np.float32) * 0.02
    w_q = np.clip(np.rint(w / (np.max(np.abs(w)) / 127.0)), -127, 127).astype(np.int32)
    w_sc = np.full(d, np.max(np.abs(w)) / 127.0, dtype=np.float32)

    row0, rows = 3 * m_img, min(m_img, s - 3 * m_img)
    out_chunk = (y_q[row0 : row0 + rows] @ w_q.T) * (sx_img[row0 : row0 + rows, None] * w_sc[None, :])
    ref_rows = (y_q[:s].astype(np.float32) * sx_img[:s, None]) @ (w_q.astype(np.float32) * w_sc[None, :]).T
    err = float(np.max(np.abs(out_chunk - ref_rows[row0 : row0 + rows])))
    assert rows > 0
    assert err < 1e-3
    assert int(np.count_nonzero(y_q[s:s_pad])) == 0


def test_rank1_lora_merge_matches_general_rank():
    rng = np.random.default_rng(7)
    out_d, in_d = 64, 128
    w0 = rng.standard_normal((out_d, in_d)).astype(np.float32)
    up = rng.standard_normal((out_d, 1)).astype(np.float32)
    down = rng.standard_normal((1, in_d)).astype(np.float32)
    strength = 0.85
    alpha = 1.0
    w_ref = w0 + (strength * alpha / 1.0) * (up @ down)
    w_fast = w0.copy()
    scale = strength * alpha
    for o in range(out_d):
        w_fast[o] += (up[o, 0] * scale) * down[0]
    assert float(np.max(np.abs(w_fast - w_ref))) < 1e-6


def test_fast_dit_cfg_pool_reuse_and_single_npu_cv_contract():
    cpp = (JNI / "at2i_fast_dit.cpp").read_text(encoding="utf-8")
    assert "std::condition_variable npu_cv;" in cpp
    assert "npu_cv[owner]" not in cpp
    assert "detect_attention_affinity_masks()" in cpp
    assert "kCpuAttnThreads = 4" in cpp
    assert "softmax_tile_to_u8_f16(" in cpp
    assert "fast_exp_neg_f16_neon(" in cpp
    assert "ctx->cur_m_img >= m_img" in cpp
    assert "ctx->cur_kt_txt >= kt_txt" in cpp
    assert "ctx->cur_mq >= mq" in cpp
    jni = (JNI / "at2i_fast_dit_jni.cpp").read_text(encoding="utf-8")
    assert "Java_com_at2i_node_vk_NativeFastDit_nativeAllocDirect" in jni
    assert "Java_com_at2i_node_vk_NativeFastDit_nativeFreeDirect" in jni
    assert "NewDirectByteBuffer" in jni
    native = (ROOT / "src" / "apk" / "node" / "com" / "at2i" / "node" / "vk" / "NativeFastDit.java").read_text(encoding="utf-8")
    assert "public static boolean isLoaded()" in native
    assert "nativeAllocDirect(long bytes)" in native
    assert "nativeFreeDirect(ByteBuffer buf)" in native
