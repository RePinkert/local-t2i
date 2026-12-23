import copy
import gc
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "executorch"))

import torch
import torch.nn as nn
from models import MossDiTBlock, MossFlux2VAEBlock, build_proxy_suite
import eval_harness
import experiment
from executorch.exir import to_edge_transform_and_lower
from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner
from executorch.backends.vulkan.utils import VkStorageType, VkMemoryLayout


def _export_opts(model, inputs, opts, dynamic_shapes=None, ref_ops=None):
    ep = torch.export.export(model, inputs, dynamic_shapes=dynamic_shapes)
    gm = ep.module()
    if experiment.rewrite_aten_gm(gm):
        ep = torch.export.export(gm, inputs, dynamic_shapes=dynamic_shapes)
    if ref_ops is None:
        ref_ops = eval_harness.count_ref_ops(model, inputs)
    edge = to_edge_transform_and_lower(ep, partitioner=[VulkanPartitioner(compile_options=opts)])
    et = edge.to_executorch()
    audit = eval_harness.inspect_lowered(edge, ref_ops)
    return {
        "pte_mb": round(len(et.buffer) / 1048576.0, 3),
        "mem_plan_mb": round(eval_harness.extract_mem_plan_bytes(et) / 1048576.0, 3),
        "vk_node_ratio": audit["vk_node_ratio"],
        "vk_part": audit["delegated_vk_partitions"],
        "heavy_fb": audit["heavy_fallback_count"],
        "outside_ops": audit["outside_ops"][:6],
    }


def bench_compile_options():
    suite = {n: (m, i) for n, m, i, _ in build_proxy_suite()}
    configs = [
        ("default_tex3d", {}),
        ("buffer_only", {"storage_type_override": VkStorageType.BUFFER}),
        ("buffer_width_packed", {"storage_type_override": VkStorageType.BUFFER, "memory_layout_override": VkMemoryLayout.TENSOR_WIDTH_PACKED}),
        ("small_tex_limits", {"small_texture_limits": True}),
        ("force_fp16", {"force_fp16": True}),
        ("force_fp16_buffer", {"force_fp16": True, "storage_type_override": VkStorageType.BUFFER}),
        ("adreno_safe_4096", {"texture_limits": (4096, 4096, 2048)}),
    ]
    out = []
    for tname in ("moss_dit_block", "moss_vae_block", "krea2_dit_block", "krea2_vae_block"):
        m, inp = suite[tname]
        for cname, opts in configs:
            rec = {"target": tname, "config": cname, "ok": False}
            try:
                rec.update(_export_opts(m, inp, opts))
                rec["ok"] = True
            except Exception as exc:
                rec["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
            out.append(rec)
            print("VKOPT:", json.dumps(rec))
    return out


def bench_dynamic_seq():
    out = []
    m = MossDiTBlock(dim=256, ffn_dim=768, heads=8).eval()
    seq_dim = torch.export.Dim("seq_len", min=16, max=4096)
    inp = (
        torch.randn(1, 64, 256),
        torch.randn(1, 64, 32),
        torch.randn(1, 6, 256),
    )
    for cname, opts in (("default", {}), ("buffer", {"storage_type_override": VkStorageType.BUFFER})):
        rec = {"target": "moss_dit_dyn_seq", "config": cname, "ok": False}
        try:
            rec.update(_export_opts(m, inp, opts, dynamic_shapes=({1: seq_dim}, {1: seq_dim}, None)))
            rec["ok"] = True
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
        out.append(rec)
        print("DYNSEQ:", json.dumps(rec))
    return out


def bench_tiled_vae_and_multiblock():
    out = []
    vae = MossFlux2VAEBlock(in_ch=96, out_ch=96, groups=32).eval()
    for sz in (32, 64, 128):
        rec = {"target": f"moss_vae_tile_{sz}", "ok": False}
        try:
            rec.update(_export_opts(vae, (torch.randn(1, 96, sz, sz),), {"small_texture_limits": True}, ref_ops=30))
            rec["ok"] = True
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
        out.append(rec)
        print("VAETILE:", json.dumps(rec))

    class TwoBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.b0 = MossDiTBlock(dim=3072, ffn_dim=8192, heads=24)
            self.b1 = MossDiTBlock(dim=3072, ffn_dim=8192, heads=24)

        def forward(self, x, rope, mod):
            x = self.b0(x, rope, mod)
            return self.b1(x, rope, mod)

    from torchao.quantization import quantize_, Int8DynamicActivationIntxWeightConfig
    from torchao.quantization.granularity import PerGroup

    t0 = time.time()
    mrec = {"target": "moss_2block_real_3072_w4a8_ptd", "ok": False}
    try:
        m2 = TwoBlock().eval()
        quantize_(m2, Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int4, weight_granularity=PerGroup(128)))
        inp = (torch.randn(1, 512, 3072), torch.randn(1, 512, 128), torch.randn(1, 6, 3072))
        ep = torch.export.export(m2, inp)
        gm = ep.module()
        if experiment.rewrite_aten_gm(gm):
            ep = torch.export.export(gm, inp)
        opts = {"external_constants_max_data_bytes": 64 * 1024 * 1024}
        edge = to_edge_transform_and_lower(ep, partitioner=[VulkanPartitioner(compile_options=opts)])
        et = edge.to_executorch()
        audit = eval_harness.inspect_lowered(edge, 100)
        ptd = sum(len(v) for v in getattr(et, "_tensor_data", {}).values()) if isinstance(getattr(et, "_tensor_data", None), dict) else 0
        mrec.update({
            "ok": True,
            "pte_mb": round(len(et.buffer) / 1048576.0, 2),
            "ptd_mb": round(ptd / 1048576.0, 2),
            "mem_plan_mb": round(eval_harness.extract_mem_plan_bytes(et) / 1048576.0, 2),
            "vk_node_ratio": audit["vk_node_ratio"],
            "vk_part": audit["delegated_vk_partitions"],
            "heavy_fb": audit["heavy_fallback_count"],
            "elapsed_s": round(time.time() - t0, 2),
        })
        del m2, inp, ep, gm, edge, et
    except Exception as exc:
        mrec["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
    gc.collect()
    out.append(mrec)
    print("MULTIBLOCK:", json.dumps(mrec))
    return out


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    res = {
        "vk_options": bench_compile_options(),
        "dynamic_seq": bench_dynamic_seq(),
        "vae_and_multiblock": bench_tiled_vae_and_multiblock(),
    }
    p = ROOT / "artifacts" / "et_phase6_latest.json"
    p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("SAVED:", p)


if __name__ == "__main__":
    main()
