import copy
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "executorch"))

import torch
import torch.nn as nn
from models import MossDiTBlock
import eval_harness
import experiment
from executorch.exir import to_edge_transform_and_lower
from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner


class LoRALinear(nn.Module):
    def __init__(self, base_linear, rank=64, scale=1.0):
        super().__init__()
        self.base = base_linear
        in_f = base_linear.in_features
        out_f = base_linear.out_features
        self.lora_a = nn.Parameter(torch.randn(rank, in_f) * 0.01)
        self.lora_b = nn.Parameter(torch.randn(out_f, rank) * 0.01)
        self.scale = scale

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        return self.base(x) + (x @ self.lora_a.t() @ self.lora_b.t()) * self.scale


class DynamicLoRAMossBlock(nn.Module):
    def __init__(self, dim=256, ffn_dim=768, heads=8, rank=64):
        super().__init__()
        self.block = MossDiTBlock(dim=dim, ffn_dim=ffn_dim, heads=heads)
        self.q_a = nn.Parameter(torch.randn(dim, rank) * 0.01)
        self.q_b = nn.Parameter(torch.randn(rank, dim) * 0.01)

    def forward(self, x, rope, mod, strength):
        out = self.block(x, rope, mod)
        return out + (x @ self.q_a @ self.q_b) * strength


def bench_lora():
    from torchao.quantization import (
        quantize_,
        IntxWeightOnlyConfig,
        Int8DynamicActivationIntxWeightConfig,
    )
    from torchao.quantization.granularity import PerGroup

    torch.manual_seed(42)
    base = MossDiTBlock(dim=256, ffn_dim=768, heads=8).eval()
    base.proj["q"] = LoRALinear(base.proj["q"], rank=64, scale=1.0)
    base.proj["v"] = LoRALinear(base.proj["v"], rank=64, scale=1.0)
    inp = (torch.randn(1, 32, 256), torch.randn(1, 32, 32), torch.randn(1, 6, 256))
    out = []
    for sc in ("fp32", "int4_wo_g128", "w4a8_g128"):
        qm = copy.deepcopy(base).eval()
        if sc == "int4_wo_g128":
            quantize_(qm, IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=PerGroup(128)))
        elif sc == "w4a8_g128":
            quantize_(qm, Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int4, weight_granularity=PerGroup(128)))
        rec = {"target": "moss_lora_r64_runtime", "scheme": sc, "ok": False}
        try:
            ep = torch.export.export(qm, inp)
            gm = ep.module()
            if experiment.rewrite_aten_gm(gm):
                ep = torch.export.export(gm, inp)
            edge = to_edge_transform_and_lower(ep, partitioner=[VulkanPartitioner()])
            et = edge.to_executorch()
            audit = eval_harness.inspect_lowered(edge, eval_harness.count_ref_ops(base, inp))
            rec.update({
                "ok": True,
                "pte_mb": round(len(et.buffer) / 1048576.0, 3),
                "mem_plan_mb": round(eval_harness.extract_mem_plan_bytes(et) / 1048576.0, 3),
                "vk_node_ratio": audit["vk_node_ratio"],
                "vk_part": audit["delegated_vk_partitions"],
                "heavy_fb": audit["heavy_fallback_count"],
                "outside_ops": audit["outside_ops"][:6],
            })
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
        out.append(rec)
        print("LORA:", json.dumps(rec), flush=True)
    dm = DynamicLoRAMossBlock(dim=256, ffn_dim=768, heads=8, rank=64).eval()
    quantize_(dm.block, Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int4, weight_granularity=PerGroup(128)))
    dinp = (torch.randn(1, 32, 256), torch.randn(1, 32, 32), torch.randn(1, 6, 256), torch.tensor([0.75]))
    drec = {"target": "moss_lora_r64_dynamic_strength", "scheme": "w4a8_g128", "ok": False}
    try:
        ep = torch.export.export(dm, dinp)
        gm = ep.module()
        if experiment.rewrite_aten_gm(gm):
            ep = torch.export.export(gm, dinp)
        edge = to_edge_transform_and_lower(ep, partitioner=[VulkanPartitioner()])
        et = edge.to_executorch()
        audit = eval_harness.inspect_lowered(edge, 60)
        drec.update({
            "ok": True,
            "pte_mb": round(len(et.buffer) / 1048576.0, 3),
            "mem_plan_mb": round(eval_harness.extract_mem_plan_bytes(et) / 1048576.0, 3),
            "vk_node_ratio": audit["vk_node_ratio"],
            "vk_part": audit["delegated_vk_partitions"],
            "heavy_fb": audit["heavy_fallback_count"],
            "outside_ops": audit["outside_ops"][:6],
        })
    except Exception as exc:
        drec["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
    out.append(drec)
    print("LORA:", json.dumps(drec), flush=True)
    return out


def bench_ptn_quant_and_gguf_api():
    info = {"gguf_export_api": [], "gguf_util_api": [], "ptn_int4": {}}
    try:
        import executorch.extension.llm.export.gguf as gmod
        info["gguf_export_api"] = [a for a in dir(gmod) if not a.startswith("_")][:25]
    except Exception as exc:
        info["gguf_export_err"] = f"{type(exc).__name__}: {str(exc)[:160]}"
    try:
        import executorch.extension.gguf_util as gu
        info["gguf_util_api"] = [a for a in dir(gu) if not a.startswith("_")][:25]
    except Exception as exc:
        info["gguf_util_err"] = f"{type(exc).__name__}: {str(exc)[:160]}"
    try:
        from executorch.exir.native import to_native
        from torchao.quantization import quantize_, IntxWeightOnlyConfig
        from torchao.quantization.granularity import PerGroup

        m = MossDiTBlock(dim=256, ffn_dim=768, heads=8).eval()
        quantize_(m, IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=PerGroup(128)))
        inp = (torch.randn(1, 32, 256), torch.randn(1, 32, 32), torch.randn(1, 6, 256))
        ep = torch.export.export(m, inp)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "moss_q4.ptn"
            to_native(ep).save(str(p))
            info["ptn_int4"] = {"ok": True, "ptn_mb": round(p.stat().st_size / 1048576.0, 3)}
    except Exception as exc:
        info["ptn_int4"] = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    print("PTN_GGUF:", json.dumps(info))
    return info


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    res = {
        "lora": bench_lora(),
        "ptn_gguf": bench_ptn_quant_and_gguf_api(),
    }
    p = ROOT / "artifacts" / "et_phase7_latest.json"
    p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("SAVED:", p)


if __name__ == "__main__":
    main()
