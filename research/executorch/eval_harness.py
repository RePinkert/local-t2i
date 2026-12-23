import json
import operator
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "executorch"))

import torch
from models import build_proxy_suite, build_realwidth_moss_block
import experiment

HEAVY_SUBSTRINGS = (
    "mm",
    "linear",
    "conv",
    "convolution",
    "attention",
    "sdpa",
    "softmax",
    "rms_norm",
    "layer_norm",
    "group_norm",
    "cumsum",
    "einsum",
)

IGNORED_TARGETS = {
    operator.getitem,
    getattr(operator, "getattribute", None),
}


def op_name(target):
    if hasattr(target, "name"):
        try:
            return str(target.name())
        except Exception:
            pass
    return str(target)


def is_heavy(name):
    low = name.lower()
    if "getitem" in low or "to_copy" in low or "clone" in low:
        return False
    return any(tok in low for tok in HEAVY_SUBSTRINGS)


def count_ref_ops(model, inputs):
    try:
        ep = torch.export.export(model, inputs)
        n = 0
        for node in ep.graph.nodes:
            if node.op == "call_function" and node.target not in IGNORED_TARGETS:
                n += 1
        return max(n, 1)
    except Exception:
        return 100


def inspect_lowered(edge_manager, ref_total_ops):
    gm = edge_manager.exported_program().graph_module
    delegated_vk = 0
    delegated_other = 0
    other_backends = []
    outside_ops = []
    heavy_fallbacks = []
    for node in gm.graph.nodes:
        if node.op != "call_function" or node.target in IGNORED_TARGETS:
            continue
        tname = op_name(node.target)
        if "executorch_call_delegate" in tname:
            lowered_attr = node.args[0]
            backend_id = "unknown"
            if hasattr(lowered_attr, "target"):
                mod = getattr(gm, lowered_attr.target, None)
                if mod is not None:
                    backend_id = getattr(mod, "backend_id", "unknown")
            if backend_id == "VulkanBackend":
                delegated_vk += 1
            else:
                delegated_other += 1
                other_backends.append(backend_id)
            continue
        if "auto_functionalized" in tname:
            continue
        outside_ops.append(tname)
        if is_heavy(tname):
            heavy_fallbacks.append(tname)
    ratio = max(0.0, 1.0 - (len(outside_ops) / float(max(ref_total_ops, 1))))
    if delegated_vk == 0:
        ratio = 0.0
    return {
        "delegated_vk_partitions": delegated_vk,
        "delegated_other_partitions": delegated_other,
        "other_backends": sorted(set(other_backends)),
        "outside_op_count": len(outside_ops),
        "outside_ops": sorted(set(outside_ops)),
        "heavy_fallback_count": len(heavy_fallbacks),
        "heavy_fallbacks": sorted(set(heavy_fallbacks)),
        "vk_node_ratio": round(ratio, 4),
    }


def extract_mem_plan_bytes(et_program):
    try:
        plans = et_program.executorch_program.execution_plan
        if not plans:
            return 0
        sizes = plans[0].non_const_buffer_sizes
        return int(sum(int(s) for s in sizes[1:])) if len(sizes) > 1 else 0
    except Exception:
        return 0


def check_runtime_if_available(pte_bytes, inputs, ref_out):
    try:
        from executorch.runtime import Runtime
    except Exception as exc:
        return {"runtime_status": "import_err", "runtime_err": str(exc)[:120], "mae": None}
    try:
        rt = Runtime.get()
        prog = rt.load_program(pte_bytes)
        method = prog.load_method("forward")
        out = method.execute(list(inputs))
        if isinstance(ref_out, tuple):
            maes = [float((o.float() - r.float()).abs().mean().item()) for o, r in zip(out, ref_out)]
            mae = max(maes) if maes else 0.0
        else:
            mae = float((out[0].float() - ref_out.float()).abs().mean().item())
        return {"runtime_status": "ok", "mae": round(mae, 6)}
    except Exception as exc:
        msg = str(exc)
        status = "backend_missing" if "backend" in msg.lower() else "runtime_err"
        return {"runtime_status": status, "runtime_err": msg[:160], "mae": None}


def evaluate_module(name, model, inputs, has_heavy_ops):
    t0 = time.time()
    with torch.no_grad():
        ref_out = model(*inputs)
    ref_ops = count_ref_ops(model, inputs)
    row = {
        "name": name,
        "has_heavy_ops": has_heavy_ops,
        "ref_ops": ref_ops,
        "export_ok": False,
        "mode": "none",
        "vk_node_ratio": 0.0,
        "heavy_fallback_count": 1 if has_heavy_ops else 0,
        "outside_op_count": 0,
        "outside_ops": [],
        "heavy_fallbacks": [],
        "delegated_vk_partitions": 0,
        "delegated_other_partitions": 0,
        "pte_mb": 0.0,
        "mem_plan_mb": 0.0,
        "runtime_status": "skipped",
        "mae": None,
        "error": "",
        "elapsed_s": 0.0,
    }
    try:
        res = experiment.export_and_lower(name, model, inputs)
        mode = res.get("mode", "vulkan_pte")
        row["mode"] = mode
        if mode == "native_ptn":
            ptn_bytes = res.get("ptn_bytes") or b""
            row["export_ok"] = len(ptn_bytes) > 0
            row["pte_mb"] = round(len(ptn_bytes) / (1024.0 * 1024.0), 3)
            row["vk_node_ratio"] = 1.0 if row["export_ok"] else 0.0
            row["heavy_fallback_count"] = 0 if row["export_ok"] else 1
            row["extra"] = res.get("extra", {})
        else:
            edge_mgr = res["edge_manager"]
            et_prog = res["et_program"]
            pte_bytes = et_prog.buffer
            audit = inspect_lowered(edge_mgr, ref_ops)
            row.update(audit)
            row["export_ok"] = True
            row["pte_mb"] = round(len(pte_bytes) / (1024.0 * 1024.0), 3)
            row["mem_plan_mb"] = round(extract_mem_plan_bytes(et_prog) / (1024.0 * 1024.0), 3)
            rt_info = check_runtime_if_available(pte_bytes, inputs, ref_out)
            row.update(rt_info)
            if row["delegated_other_partitions"] > 0:
                row["error"] = "non_vulkan_delegate:" + ",".join(row["other_backends"])
            row["extra"] = res.get("extra", {})
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {str(exc)[:260]}"
        row["traceback_tail"] = traceback.format_exc()[-600:]
    row["elapsed_s"] = round(time.time() - t0, 2)
    return row


def compute_score(rows):
    n = len(rows)
    export_pass = sum(1 for r in rows if r["export_ok"])
    avg_ratio = sum(r["vk_node_ratio"] for r in rows) / max(n, 1)
    heavy_fb = sum(r["heavy_fallback_count"] for r in rows)
    non_vk = sum(r["delegated_other_partitions"] for r in rows)
    score = 0.0
    score += 350.0 * (export_pass / max(n, 1))
    score += 400.0 * avg_ratio
    score += max(0.0, 200.0 - 25.0 * heavy_fb)
    if non_vk == 0 and export_pass > 0:
        score += 50.0
    return round(score, 2), export_pass, round(avg_ratio, 4), heavy_fb


def run_realwidth_check():
    try:
        m, inputs = build_realwidth_moss_block()
        t0 = time.time()
        res = experiment.export_and_lower("moss_dit_block_realwidth", m, inputs)
        edge_mgr = res["edge_manager"]
        et_prog = res["et_program"]
        pte_mb = round(len(et_prog.buffer) / (1024.0 * 1024.0), 2)
        mem_mb = round(extract_mem_plan_bytes(et_prog) / (1024.0 * 1024.0), 2)
        audit = inspect_lowered(edge_mgr, 50)
        return {
            "ok": True,
            "pte_mb": pte_mb,
            "mem_plan_mb": mem_mb,
            "vk_node_ratio": audit["vk_node_ratio"],
            "heavy_fallback_count": audit["heavy_fallback_count"],
            "outside_ops": audit["outside_ops"],
            "elapsed_s": round(time.time() - t0, 2),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:240]}"}


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    out_json = ROOT / "artifacts" / "et_eval_latest.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    suite = build_proxy_suite()
    rows = []
    for name, model, inputs, has_heavy in suite:
        rows.append(evaluate_module(name, model, inputs, has_heavy))
    score, export_pass, avg_ratio, heavy_fb = compute_score(rows)
    unique_fb = sorted({op for r in rows for op in r["outside_ops"]})
    unique_heavy = sorted({op for r in rows for op in r["heavy_fallbacks"]})
    total_pte = round(sum(r["pte_mb"] for r in rows), 3)
    total_mem = round(sum(r["mem_plan_mb"] for r in rows), 3)
    realwidth = None
    if os.environ.get("AT2I_RUN_REALWIDTH", "0") == "1":
        realwidth = run_realwidth_check()
    report = {
        "score": score,
        "export_pass": f"{export_pass}/{len(rows)}",
        "vk_node_ratio": avg_ratio,
        "heavy_fb": heavy_fb,
        "pte_mb": total_pte,
        "mem_plan_mb": total_mem,
        "unique_fallback_ops": unique_fb,
        "unique_heavy_fallbacks": unique_heavy,
        "modules": rows,
        "realwidth_moss": realwidth,
    }
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("---")
    print(f"score:            {score}")
    print(f"export_pass:      {export_pass}/{len(rows)}")
    print(f"vk_node_ratio:    {avg_ratio:.4f}")
    print(f"heavy_fb:         {heavy_fb}")
    print(f"pte_mb:           {total_pte:.3f}")
    print(f"mem_plan_mb:      {total_mem:.3f}")
    print(f"unique_heavy_fb:  {','.join(unique_heavy) if unique_heavy else 'none'}")
    print(f"unique_fb_ops:    {','.join(unique_fb) if unique_fb else 'none'}")
    for r in rows:
        print(
            f"MOD {r['name']}: exp={int(r['export_ok'])} ratio={r['vk_node_ratio']:.4f} "
            f"vk_part={r['delegated_vk_partitions']} out={r['outside_op_count']} "
            f"heavy={r['heavy_fallback_count']} pte={r['pte_mb']:.3f}MB "
            f"mem={r['mem_plan_mb']:.3f}MB rt={r['runtime_status']} err={r['error'][:100]}"
        )
    if realwidth is not None:
        print("REALWIDTH_MOSS:", json.dumps(realwidth))


if __name__ == "__main__":
    main()
