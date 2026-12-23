import copy
import gc
import inspect
import json
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "executorch"))

import torch
from models import build_proxy_suite, MossDiTBlock
import eval_harness
import experiment
from executorch.exir import to_edge_transform_and_lower
from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner


def test_dq8ca():
    from torchao.quantization import quantize_, Int8DynamicActivationIntxWeightConfig
    from torchao.quantization.granularity import PerGroup

    sig = str(inspect.signature(Int8DynamicActivationIntxWeightConfig.__init__))
    print("DQ8CA_SIG:", sig)
    suite = {n: (m, i) for n, m, i, _ in build_proxy_suite()}
    out = []
    for tname in ("moss_dit_block", "krea2_dit_block", "moss_te_hybrid"):
        m, inp = suite[tname]
        qm = copy.deepcopy(m).eval()
        rec = {"target": tname, "ok": False}
        t0 = time.time()
        try:
            cfg = Int8DynamicActivationIntxWeightConfig(
                weight_dtype=torch.int4,
                weight_granularity=PerGroup(128),
            )
            quantize_(qm, cfg)
            ep = torch.export.export(qm, inp)
            gm = ep.module()
            if experiment.rewrite_aten_gm(gm):
                ep = torch.export.export(gm, inp)
            edge = to_edge_transform_and_lower(ep, partitioner=[VulkanPartitioner()])
            et = edge.to_executorch()
            audit = eval_harness.inspect_lowered(edge, eval_harness.count_ref_ops(m, inp))
            rec.update({
                "ok": True,
                "pte_mb": round(len(et.buffer) / 1048576.0, 3),
                "mem_plan_mb": round(eval_harness.extract_mem_plan_bytes(et) / 1048576.0, 3),
                "vk_node_ratio": audit["vk_node_ratio"],
                "vk_part": audit["delegated_vk_partitions"],
                "heavy_fb": audit["heavy_fallback_count"],
                "outside_ops": audit["outside_ops"][:8],
            })
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:220]}"
        rec["elapsed_s"] = round(time.time() - t0, 2)
        out.append(rec)
        print("DQ8CA:", json.dumps(rec))
    return out


def diagnose_ptn_strides():
    from executorch.exir.native import to_native

    suite = {n: (m, i) for n, m, i, _ in build_proxy_suite()}
    out = []
    with tempfile.TemporaryDirectory() as td:
        for name in ("moss_rope_time", "moss_te_hybrid", "krea2_dit_block"):
            m, inp = suite[name]
            ep = torch.export.export(m, inp)
            gm = ep.module()
            if experiment.rewrite_aten_gm(gm):
                ep = torch.export.export(gm, inp)
            zero_stride_nodes = []
            for n in ep.graph.nodes:
                v = n.meta.get("val")
                if isinstance(v, torch.Tensor):
                    try:
                        st = v.stride()
                        if any(s == 0 for s in st):
                            zero_stride_nodes.append(f"{n.name}:{n.target}:shape={list(v.shape)}:stride={list(st)}")
                    except Exception:
                        pass
            rec = {"target": name, "zero_stride_nodes": zero_stride_nodes[:6], "ok": False}
            try:
                pkg = to_native(ep)
                p = Path(td) / f"{name}.ptn"
                pkg.save(str(p))
                rec["ok"] = True
                rec["ptn_mb"] = round(p.stat().st_size / 1048576.0, 3)
            except Exception as exc:
                rec["error"] = str(exc)[:180]
                rec["tb_tail"] = traceback.format_exc()[-400:]
            out.append(rec)
            print("PTN_DIAG:", json.dumps(rec))
    return out


def test_moss_seq4096():
    t0 = time.time()
    rec = {"target": "moss_real_3072_fp16_s4096", "ok": False}
    try:
        m = MossDiTBlock(dim=3072, ffn_dim=8192, heads=24).eval().half()
        inp = (
            torch.randn(1, 4096, 3072, dtype=torch.float16),
            torch.randn(1, 4096, 128, dtype=torch.float16),
            torch.randn(1, 6, 3072, dtype=torch.float16),
        )
        ep = torch.export.export(m, inp)
        gm = ep.module()
        if experiment.rewrite_aten_gm(gm):
            ep = torch.export.export(gm, inp)
        edge = to_edge_transform_and_lower(ep, partitioner=[VulkanPartitioner()])
        et = edge.to_executorch()
        audit = eval_harness.inspect_lowered(edge, 50)
        rec.update({
            "ok": True,
            "pte_mb": round(len(et.buffer) / 1048576.0, 2),
            "mem_plan_mb": round(eval_harness.extract_mem_plan_bytes(et) / 1048576.0, 2),
            "vk_node_ratio": audit["vk_node_ratio"],
            "heavy_fb": audit["heavy_fallback_count"],
        })
        del m, inp, ep, gm, edge, et
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:220]}"
    rec["elapsed_s"] = round(time.time() - t0, 2)
    gc.collect()
    print("SEQ4096:", json.dumps(rec))
    return rec


def main():
    res = {
        "dq8ca": test_dq8ca(),
        "ptn_diag": diagnose_ptn_strides(),
        "seq4096": test_moss_seq4096(),
    }
    out_p = ROOT / "artifacts" / "et_phase3_latest.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("SAVED:", out_p)


if __name__ == "__main__":
    main()
