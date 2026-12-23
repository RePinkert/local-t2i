import copy
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "executorch"))

import torch
from models import MossDiTBlock, Krea2DiTBlock, build_proxy_suite
import eval_harness
import experiment
from executorch.exir import to_edge_transform_and_lower
from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner


def _apply_quant(model, scheme):
    from torchao.quantization import (
        quantize_,
        Int8WeightOnlyConfig,
        Int8DynamicActivationInt8WeightConfig,
        IntxWeightOnlyConfig,
        Int8DynamicActivationIntxWeightConfig,
    )
    from torchao.quantization.granularity import PerGroup

    m = copy.deepcopy(model).eval()
    if scheme == "fp32":
        return m
    if scheme == "fp16":
        return m.half()
    if scheme == "int8_wo":
        quantize_(m, Int8WeightOnlyConfig())
        return m
    if scheme == "int8_da_int8_w":
        quantize_(m, Int8DynamicActivationInt8WeightConfig())
        return m
    if scheme == "int4_wo_g128":
        quantize_(m, IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=PerGroup(128)))
        return m
    if scheme == "int8_da_int4_g128":
        quantize_(m, Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int4, granularity=PerGroup(128)))
        return m
    raise ValueError(scheme)


def _export_vulkan(model, inputs, compile_options=None):
    ep = torch.export.export(model, inputs)
    gm = ep.module()
    if experiment.rewrite_aten_gm(gm):
        ep = torch.export.export(gm, inputs)
    vp = VulkanPartitioner(compile_options=compile_options) if compile_options else VulkanPartitioner()
    edge = to_edge_transform_and_lower(ep, partitioner=[vp])
    et = edge.to_executorch()
    return edge, et


def bench_quant():
    suite = {n: (m, i) for n, m, i, _ in build_proxy_suite()}
    targets = ["moss_dit_block", "krea2_dit_block", "moss_te_hybrid"]
    schemes = ["fp32", "int8_wo", "int8_da_int8_w", "int4_wo_g128", "int8_da_int4_g128"]
    out = []
    for tname in targets:
        base_m, inp = suite[tname]
        for sc in schemes:
            t0 = time.time()
            rec = {"target": tname, "scheme": sc, "ok": False}
            try:
                qm = _apply_quant(base_m, sc)
                ref_ops = eval_harness.count_ref_ops(base_m, inp)
                edge, et = _export_vulkan(qm, inp)
                audit = eval_harness.inspect_lowered(edge, ref_ops)
                rec.update({
                    "ok": True,
                    "pte_mb": round(len(et.buffer) / (1024.0 * 1024.0), 3),
                    "mem_plan_mb": round(eval_harness.extract_mem_plan_bytes(et) / (1024.0 * 1024.0), 3),
                    "vk_node_ratio": audit["vk_node_ratio"],
                    "vk_part": audit["delegated_vk_partitions"],
                    "out_ops": audit["outside_op_count"],
                    "heavy_fb": audit["heavy_fallback_count"],
                    "outside_ops": audit["outside_ops"][:8],
                })
                del qm, edge, et
            except Exception as exc:
                rec["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
            rec["elapsed_s"] = round(time.time() - t0, 2)
            out.append(rec)
            print("QUANT:", json.dumps(rec))
            gc.collect()
    return out


def bench_realwidth_quant_and_scale():
    out = []
    torch.manual_seed(42)
    m_moss = MossDiTBlock(dim=3072, ffn_dim=8192, heads=24).eval()
    for sc in ("int8_da_int4_g128", "int4_wo_g128"):
        t0 = time.time()
        rec = {"target": "moss_real_3072", "scheme": sc, "ok": False}
        try:
            inp = (
                torch.randn(1, 64, 3072, dtype=torch.float32),
                torch.randn(1, 64, 128, dtype=torch.float32),
                torch.randn(1, 6, 3072, dtype=torch.float32),
            )
            qm = _apply_quant(m_moss, sc)
            edge, et = _export_vulkan(qm, inp, compile_options={"external_constants_max_data_bytes": 16 * 1024 * 1024})
            audit = eval_harness.inspect_lowered(edge, 50)
            ptd_bytes = sum(len(v) for v in getattr(et, "_tensor_data", {}).values()) if isinstance(getattr(et, "_tensor_data", None), dict) else 0
            rec.update({
                "ok": True,
                "pte_mb": round(len(et.buffer) / (1024.0 * 1024.0), 2),
                "ptd_mb": round(ptd_bytes / (1024.0 * 1024.0), 2),
                "mem_plan_mb": round(eval_harness.extract_mem_plan_bytes(et) / (1024.0 * 1024.0), 2),
                "vk_node_ratio": audit["vk_node_ratio"],
                "vk_part": audit["delegated_vk_partitions"],
                "heavy_fb": audit["heavy_fallback_count"],
                "outside_ops": audit["outside_ops"][:8],
            })
            del qm, edge, et, inp
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
        rec["elapsed_s"] = round(time.time() - t0, 2)
        out.append(rec)
        print("REAL_MOSS:", json.dumps(rec))
        gc.collect()
    m_moss_h = m_moss.half()
    for seq in (512, 1024):
        t0 = time.time()
        rec = {"target": f"moss_real_3072_fp16_s{seq}", "ok": False}
        try:
            inp = (
                torch.randn(1, seq, 3072, dtype=torch.float16),
                torch.randn(1, seq, 128, dtype=torch.float16),
                torch.randn(1, 6, 3072, dtype=torch.float16),
            )
            edge, et = _export_vulkan(m_moss_h, inp)
            audit = eval_harness.inspect_lowered(edge, 50)
            rec.update({
                "ok": True,
                "pte_mb": round(len(et.buffer) / (1024.0 * 1024.0), 2),
                "mem_plan_mb": round(eval_harness.extract_mem_plan_bytes(et) / (1024.0 * 1024.0), 2),
                "vk_node_ratio": audit["vk_node_ratio"],
                "heavy_fb": audit["heavy_fallback_count"],
            })
            del edge, et, inp
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
        rec["elapsed_s"] = round(time.time() - t0, 2)
        out.append(rec)
        print("SCALE_MOSS:", json.dumps(rec))
        gc.collect()
    del m_moss, m_moss_h
    gc.collect()
    t0 = time.time()
    krec = {"target": "krea2_real_6144_int4_wo_g128", "ok": False}
    try:
        m_k = Krea2DiTBlock(hidden_size=6144, intermediate_size=24576, num_heads=48, num_kv_heads=12).eval()
        qm_k = _apply_quant(m_k, "int4_wo_g128")
        del m_k
        gc.collect()
        inp_k = (
            torch.randn(1, 64, 6144, dtype=torch.float32),
            torch.randn(1, 1, 6 * 6144, dtype=torch.float32),
            torch.cos(torch.randn(64, 128, dtype=torch.float32)),
            torch.sin(torch.randn(64, 128, dtype=torch.float32)),
            torch.ones(1, 1, 1, 64, dtype=torch.bool),
        )
        edge, et = _export_vulkan(qm_k, inp_k)
        audit = eval_harness.inspect_lowered(edge, 60)
        krec.update({
            "ok": True,
            "pte_mb": round(len(et.buffer) / (1024.0 * 1024.0), 2),
            "mem_plan_mb": round(eval_harness.extract_mem_plan_bytes(et) / (1024.0 * 1024.0), 2),
            "vk_node_ratio": audit["vk_node_ratio"],
            "heavy_fb": audit["heavy_fallback_count"],
            "outside_ops": audit["outside_ops"][:8],
        })
        del qm_k, edge, et, inp_k
    except Exception as exc:
        krec["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
    krec["elapsed_s"] = round(time.time() - t0, 2)
    out.append(krec)
    print("REAL_KREA2:", json.dumps(krec))
    gc.collect()
    return out


def bench_native_ptn():
    from executorch.exir.native import to_native

    out = []
    with tempfile.TemporaryDirectory() as td:
        for name, model, inputs, _ in build_proxy_suite():
            t0 = time.time()
            rec = {"target": name, "ok": False}
            try:
                ep = torch.export.export(model, inputs)
                gm = ep.module()
                if experiment.rewrite_aten_gm(gm):
                    ep = torch.export.export(gm, inputs)
                pkg = to_native(ep)
                p = Path(td) / f"{name}.ptn"
                pkg.save(str(p))
                rec.update({"ok": True, "ptn_mb": round(p.stat().st_size / (1024.0 * 1024.0), 3)})
            except Exception as exc:
                rec["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            rec["elapsed_s"] = round(time.time() - t0, 2)
            out.append(rec)
            print("PTN:", json.dumps(rec))
    return out


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    res = {
        "quant_proxy": bench_quant(),
        "realwidth": bench_realwidth_quant_and_scale(),
        "native_ptn": bench_native_ptn(),
    }
    out_p = ROOT / "artifacts" / "et_phase2_latest.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("SAVED:", out_p)


if __name__ == "__main__":
    main()
