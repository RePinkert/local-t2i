import copy
import gc
import json
import math
import os
import sys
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
        IntxWeightOnlyConfig,
        Int8DynamicActivationIntxWeightConfig,
    )
    from torchao.quantization.granularity import PerGroup

    m = copy.deepcopy(model).eval()
    if scheme == "fp32":
        return m
    if scheme.startswith("int4_wo_g"):
        g = int(scheme.split("g")[1])
        quantize_(m, IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=PerGroup(g)))
        return m
    if scheme.startswith("w4a8_g"):
        g = int(scheme.split("g")[1])
        quantize_(m, Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int4, weight_granularity=PerGroup(g)))
        return m
    raise ValueError(scheme)


def _metrics(ref, got):
    a = ref.detach().float().reshape(-1)
    b = got.detach().float().reshape(-1)
    diff = a - b
    mae = float(diff.abs().mean().item())
    mse = float((diff * diff).mean().item())
    sig = float((a * a).mean().item())
    snr = 10.0 * math.log10(max(sig, 1e-12) / max(mse, 1e-12)) if mse > 0 else 999.0
    cos = float(torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())
    return {"mae": round(mae, 6), "snr_db": round(snr, 2), "cosine": round(cos, 6)}


def bench_pareto():
    suite = {n: (m, i) for n, m, i, _ in build_proxy_suite()}
    schemes = ["int4_wo_g32", "int4_wo_g128", "w4a8_g32", "w4a8_g128"]
    out = []
    jl = ROOT / "artifacts" / "et_phase5.jsonl"
    jl.parent.mkdir(parents=True, exist_ok=True)
    for tname in ("moss_dit_block", "krea2_dit_block", "moss_te_hybrid"):
        base_m, inp = suite[tname]
        with torch.no_grad():
            ref = base_m(*inp)
        ref_ops = eval_harness.count_ref_ops(base_m, inp)
        for sc in schemes:
            t0 = time.time()
            rec = {"target": tname, "scheme": sc, "ok": False}
            try:
                qm = _apply_quant(base_m, sc)
                with torch.no_grad():
                    got = qm(*inp)
                rec.update(_metrics(ref, got))
                ep = torch.export.export(qm, inp)
                gm = ep.module()
                if experiment.rewrite_aten_gm(gm):
                    ep = torch.export.export(gm, inp)
                edge = to_edge_transform_and_lower(ep, partitioner=[VulkanPartitioner()])
                et = edge.to_executorch()
                audit = eval_harness.inspect_lowered(edge, ref_ops)
                rec.update({
                    "ok": True,
                    "pte_mb": round(len(et.buffer) / 1048576.0, 3),
                    "mem_plan_mb": round(eval_harness.extract_mem_plan_bytes(et) / 1048576.0, 3),
                    "vk_node_ratio": audit["vk_node_ratio"],
                    "heavy_fb": audit["heavy_fallback_count"],
                })
                del qm, ep, gm, edge, et
            except Exception as exc:
                rec["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
            rec["elapsed_s"] = round(time.time() - t0, 2)
            out.append(rec)
            line = "PARETO: " + json.dumps(rec)
            print(line, flush=True)
            with open(jl, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            gc.collect()
    return out


def bench_realwidth_w4a8_and_fhd():
    out = []
    jl = ROOT / "artifacts" / "et_phase5.jsonl"
    m_moss = MossDiTBlock(dim=3072, ffn_dim=8192, heads=24).eval()
    for sc, seq in (("w4a8_g128", 64), ("w4a8_g128", 4096), ("w4a8_g128", 7904)):
        t0 = time.time()
        rec = {"target": f"moss_3072_{sc}_s{seq}", "ok": False}
        try:
            qm = _apply_quant(m_moss, sc)
            inp = (
                torch.randn(1, seq, 3072, dtype=torch.float32),
                torch.randn(1, seq, 128, dtype=torch.float32),
                torch.randn(1, 6, 3072, dtype=torch.float32),
            )
            ep = torch.export.export(qm, inp)
            gm = ep.module()
            if experiment.rewrite_aten_gm(gm):
                ep = torch.export.export(gm, inp)
            opts = {"external_constants_max_data_bytes": 64 * 1024 * 1024}
            edge = to_edge_transform_and_lower(ep, partitioner=[VulkanPartitioner(compile_options=opts)])
            et = edge.to_executorch()
            audit = eval_harness.inspect_lowered(edge, 50)
            ptd = sum(len(v) for v in getattr(et, "_tensor_data", {}).values()) if isinstance(getattr(et, "_tensor_data", None), dict) else 0
            rec.update({
                "ok": True,
                "pte_mb": round(len(et.buffer) / 1048576.0, 2),
                "ptd_mb": round(ptd / 1048576.0, 2),
                "mem_plan_mb": round(eval_harness.extract_mem_plan_bytes(et) / 1048576.0, 2),
                "vk_node_ratio": audit["vk_node_ratio"],
                "heavy_fb": audit["heavy_fallback_count"],
            })
            del qm, inp, ep, gm, edge, et
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
        rec["elapsed_s"] = round(time.time() - t0, 2)
        out.append(rec)
        line = "REAL_MOSS_P5: " + json.dumps(rec)
        print(line, flush=True)
        with open(jl, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        gc.collect()
    del m_moss
    gc.collect()
    t0 = time.time()
    krec = {"target": "krea2_6144_w4a8_g128_ptd", "ok": False}
    try:
        m_k = Krea2DiTBlock(hidden_size=6144, intermediate_size=24576, num_heads=48, num_kv_heads=12).eval()
        qm_k = _apply_quant(m_k, "w4a8_g128")
        del m_k
        gc.collect()
        inp_k = (
            torch.randn(1, 64, 6144, dtype=torch.float32),
            torch.randn(1, 1, 6 * 6144, dtype=torch.float32),
            torch.cos(torch.randn(64, 128, dtype=torch.float32)),
            torch.sin(torch.randn(64, 128, dtype=torch.float32)),
            torch.ones(1, 1, 1, 64, dtype=torch.bool),
        )
        ep = torch.export.export(qm_k, inp_k)
        gm = ep.module()
        if experiment.rewrite_aten_gm(gm):
            ep = torch.export.export(gm, inp_k)
        opts = {"external_constants_max_data_bytes": 128 * 1024 * 1024}
        edge = to_edge_transform_and_lower(ep, partitioner=[VulkanPartitioner(compile_options=opts)])
        et = edge.to_executorch()
        audit = eval_harness.inspect_lowered(edge, 60)
        ptd = sum(len(v) for v in getattr(et, "_tensor_data", {}).values()) if isinstance(getattr(et, "_tensor_data", None), dict) else 0
        krec.update({
            "ok": True,
            "pte_mb": round(len(et.buffer) / 1048576.0, 2),
            "ptd_mb": round(ptd / 1048576.0, 2),
            "mem_plan_mb": round(eval_harness.extract_mem_plan_bytes(et) / 1048576.0, 2),
            "vk_node_ratio": audit["vk_node_ratio"],
            "heavy_fb": audit["heavy_fallback_count"],
        })
        del qm_k, inp_k, ep, gm, edge, et
    except Exception as exc:
        krec["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
    krec["elapsed_s"] = round(time.time() - t0, 2)
    out.append(krec)
    line = "REAL_KREA2_P5: " + json.dumps(krec)
    print(line, flush=True)
    with open(jl, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    gc.collect()
    return out


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    res = {
        "pareto": bench_pareto(),
        "realwidth": bench_realwidth_w4a8_and_fhd(),
    }
    p = ROOT / "artifacts" / "et_phase5_latest.json"
    p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("SAVED:", p)


if __name__ == "__main__":
    main()
