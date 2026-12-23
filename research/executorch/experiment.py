import math
import torch
from executorch.exir import to_edge_transform_and_lower
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass
from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner


def downcast_fp64_gm(gm):
    changed = False
    for node in list(gm.graph.nodes):
        if node.op != "call_function":
            continue
        tgt = str(node.target)
        if node.kwargs.get("dtype") == torch.float64:
            kw = dict(node.kwargs)
            kw["dtype"] = torch.float32
            node.kwargs = kw
            changed = True
        if node.target == torch.ops.aten._to_copy.default and node.kwargs.get("dtype") == torch.float64:
            kw = dict(node.kwargs)
            kw["dtype"] = torch.float32
            node.kwargs = kw
            changed = True
        if "double" in tgt:
            with gm.graph.inserting_before(node):
                rep = gm.graph.call_function(torch.ops.aten._to_copy.default, (node.args[0],), {"dtype": torch.float32})
            node.replace_all_uses_with(rep)
            gm.graph.erase_node(node)
            changed = True
    if changed:
        gm.graph.eliminate_dead_code()
        gm.recompile()
    return changed


class AddScalarAndPowRewritePass(ExportPass):
    def _scalar_tensor(self, val, ref_proxy, meta):
        dtype = torch.float32
        if hasattr(ref_proxy, "node") and "val" in ref_proxy.node.meta:
            mv = ref_proxy.node.meta["val"]
            if hasattr(mv, "dtype"):
                dtype = mv.dtype
        return super().call_operator(
            exir_ops.edge.aten.full.default,
            ([1], float(val)),
            {"dtype": dtype, "layout": torch.strided, "device": torch.device("cpu")},
            meta,
        )

    def call_operator(self, op, args, kwargs, meta):
        op_str = str(op)
        if op_str in ("aten.add.Scalar", "aten.add.Scalar.default") or op == exir_ops.edge.aten.add.Scalar.default:
            x, scalar = args[0], args[1]
            alpha = kwargs.get("alpha", 1)
            val = float(scalar) * float(alpha)
            t = self._scalar_tensor(val, x, meta)
            return super().call_operator(exir_ops.edge.aten.add.Tensor.default, (x, t), {}, meta)
        if op_str in ("aten.pow.Scalar", "aten.pow.Scalar.default") or op == exir_ops.edge.aten.pow.Scalar.default:
            base, exp_t = args[0], args[1]
            log_b = self._scalar_tensor(math.log(float(base)), exp_t, meta)
            prod = super().call_operator(exir_ops.edge.aten.mul.Tensor.default, (exp_t, log_b), {}, meta)
            return super().call_operator(exir_ops.edge.aten.exp.default, (prod,), {}, meta)
        return super().call_operator(op, args, kwargs, meta)


def export_and_lower(name, model, inputs):
    ep = torch.export.export(model, inputs)
    gm = ep.module()
    if downcast_fp64_gm(gm):
        ep = torch.export.export(gm, inputs)
    edge = to_edge_transform_and_lower(
        ep,
        transform_passes=[AddScalarAndPowRewritePass()],
        partitioner=[VulkanPartitioner()],
    )
    et = edge.to_executorch()
    return {
        "mode": "vulkan_pte",
        "edge_manager": edge,
        "et_program": et,
        "extra": {"strategy": "exp1_add_scalar_pow_fp64"},
    }
