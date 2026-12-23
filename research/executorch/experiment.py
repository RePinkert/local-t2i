import math
import torch
from executorch.exir import to_edge_transform_and_lower
from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner


def _register_buf(gm, name, tensor):
    if hasattr(gm, name):
        return name
    gm.register_buffer(name, tensor)
    return name


def rewrite_aten_gm(gm):
    changed = False
    counter = 0
    for node in list(gm.graph.nodes):
        if node.op != "call_function":
            continue
        tgt = node.target
        tstr = str(tgt)
        if tgt == torch.ops.aten._assert_tensor_metadata.default:
            gm.graph.erase_node(node)
            changed = True
            continue
        if node.kwargs.get("dtype") == torch.float64:
            kw = dict(node.kwargs)
            kw["dtype"] = torch.float32
            node.kwargs = kw
            changed = True
        if "double" in tstr:
            with gm.graph.inserting_before(node):
                rep = gm.graph.call_function(torch.ops.aten._to_copy.default, (node.args[0],), {"dtype": torch.float32})
            node.replace_all_uses_with(rep)
            gm.graph.erase_node(node)
            changed = True
            continue
        if tgt == torch.ops.aten.pow.Scalar:
            base, exp_t = node.args[0], node.args[1]
            bname = f"_et_logb_{counter}"
            counter += 1
            _register_buf(gm, bname, torch.tensor([math.log(float(base))], dtype=torch.float32))
            with gm.graph.inserting_before(node):
                lb = gm.graph.get_attr(bname)
                prod = gm.graph.call_function(torch.ops.aten.mul.Tensor, (exp_t, lb))
                rep = gm.graph.call_function(torch.ops.aten.exp.default, (prod,))
            node.replace_all_uses_with(rep)
            gm.graph.erase_node(node)
            changed = True
            continue
        if tgt == torch.ops.aten.rms_norm.default:
            x, norm_shape, weight, eps = node.args[0], node.args[1], node.args[2], node.args[3]
            eps_val = 1e-5 if eps is None else float(eps)
            bname = f"_et_eps_{counter}"
            counter += 1
            _register_buf(gm, bname, torch.tensor([eps_val], dtype=torch.float32))
            dims = list(range(-len(norm_shape), 0))
            with gm.graph.inserting_before(node):
                ep_buf = gm.graph.get_attr(bname)
                sq = gm.graph.call_function(torch.ops.aten.mul.Tensor, (x, x))
                mean = gm.graph.call_function(torch.ops.aten.mean.dim, (sq, dims, True))
                denom = gm.graph.call_function(torch.ops.aten.add.Tensor, (mean, ep_buf))
                inv = gm.graph.call_function(torch.ops.aten.rsqrt.default, (denom,))
                y = gm.graph.call_function(torch.ops.aten.mul.Tensor, (x, inv))
                if weight is not None:
                    y = gm.graph.call_function(torch.ops.aten.mul.Tensor, (y, weight))
            node.replace_all_uses_with(y)
            gm.graph.erase_node(node)
            changed = True
            continue
    if changed:
        gm.graph.eliminate_dead_code()
        gm.recompile()
    return changed


def export_and_lower(name, model, inputs):
    ep = torch.export.export(model, inputs)
    gm = ep.module()
    if rewrite_aten_gm(gm):
        ep = torch.export.export(gm, inputs)
    edge = to_edge_transform_and_lower(
        ep,
        partitioner=[VulkanPartitioner()],
    )
    et = edge.to_executorch()
    return {
        "mode": "vulkan_pte",
        "edge_manager": edge,
        "et_program": et,
        "extra": {"strategy": "exp1_rms_norm_pow_fp64_aten"},
    }
