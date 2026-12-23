import math
import torch
from executorch.exir import to_edge_transform_and_lower
from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner


def _register_buf(gm, name, tensor):
    if hasattr(gm, name):
        return name
    gm.register_buffer(name, tensor)
    return name


def _replace_fp64_args(seq):
    changed = False
    out = []
    for item in seq:
        if item == torch.float64:
            out.append(torch.float32)
            changed = True
        else:
            out.append(item)
    return tuple(out), changed


def _is_causal_t1_pad(node):
    if node.op != "call_function" or node.target != torch.ops.aten.pad.default:
        return False
    pad = list(node.args[1]) if len(node.args) > 1 else []
    if len(pad) != 6:
        return False
    if pad[:4] != [0, 0, 0, 0] or pad[5] != 0 or pad[4] <= 0:
        return False
    return True


def _has_t1_conv3d_pipeline(gm):
    found_conv = False
    allowed = {
        torch.ops.aten.group_norm.default,
        torch.ops.aten.silu.default,
        torch.ops.aten.pad.default,
        torch.ops.aten.conv3d.default,
        torch.ops.aten.add.Tensor,
        torch.ops.aten.mul.Tensor,
        torch.ops.aten._assert_tensor_metadata.default,
    }
    for node in gm.graph.nodes:
        if node.op == "call_function":
            if node.target not in allowed:
                return False
            if node.target == torch.ops.aten.conv3d.default:
                inp = node.args[0]
                stride = list(node.args[3]) if len(node.args) > 3 else [1, 1, 1]
                padding = list(node.args[4]) if len(node.args) > 4 else [0, 0, 0]
                w_val = node.args[1].meta.get("val")
                raw_x = inp.args[0] if _is_causal_t1_pad(inp) else None
                raw_val = raw_x.meta.get("val") if raw_x is not None else None
                if (
                    raw_val is None
                    or raw_val.ndim != 5
                    or raw_val.shape[2] != 1
                    or w_val is None
                    or stride[0] != 1
                    or padding[0] != 0
                    or int(inp.args[1][4]) != int(w_val.shape[2]) - 1
                ):
                    return False
                found_conv = True
    return found_conv


def _get_const_tensor(gm, node):
    if not isinstance(node, torch.fx.Node) or node.op != "get_attr":
        return None
    cur = gm
    for part in str(node.target).split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    if isinstance(cur, torch.Tensor):
        return cur
    return None


def _try_fold_const_scalar_op(gm, node, bname):
    tgt = node.target
    if tgt not in (
        torch.ops.aten.add.Tensor,
        torch.ops.aten.sub.Tensor,
        torch.ops.aten.mul.Tensor,
    ):
        return None
    if len(node.args) != 2:
        return None
    a, b = node.args[0], node.args[1]
    if tgt == torch.ops.aten.add.Tensor and len(node.kwargs) > 0:
        if any(k != "alpha" for k in node.kwargs):
            return None
    alpha = float(node.kwargs.get("alpha", 1)) if node.kwargs else 1.0
    is_scalar_a = isinstance(a, (int, float)) and not isinstance(a, bool)
    is_scalar_b = isinstance(b, (int, float)) and not isinstance(b, bool)
    if is_scalar_b:
        t = _get_const_tensor(gm, a)
        if t is None or not t.is_floating_point():
            return None
        base = t.detach().clone()
        s = float(b)
        if tgt == torch.ops.aten.add.Tensor:
            out = base + s * alpha
        elif tgt == torch.ops.aten.sub.Tensor:
            out = base - s * alpha
        else:
            out = base * s
    elif is_scalar_a:
        t = _get_const_tensor(gm, b)
        if t is None or not t.is_floating_point():
            return None
        base = t.detach().clone()
        s = float(a)
        if tgt == torch.ops.aten.add.Tensor:
            out = s + base * alpha
        elif tgt == torch.ops.aten.sub.Tensor:
            out = s - base * alpha
        else:
            out = s * base
    else:
        return None
    val = node.meta.get("val")
    if val is not None and isinstance(val, torch.Tensor) and out.dtype != val.dtype:
        out = out.to(val.dtype)
    _register_buf(gm, bname, out.contiguous())
    return bname


def _fold_t1_conv3d_graph(gm):
    if not _has_t1_conv3d_pipeline(gm):
        return False
    weight_nodes = set()
    for node in gm.graph.nodes:
        if node.op == "call_function":
            if node.target == torch.ops.aten.conv3d.default:
                weight_nodes.add(node.args[1])
                if len(node.args) > 2 and isinstance(node.args[2], torch.fx.Node):
                    weight_nodes.add(node.args[2])
            elif node.target == torch.ops.aten.group_norm.default:
                for idx in (2, 3):
                    if len(node.args) > idx and isinstance(node.args[idx], torch.fx.Node):
                        weight_nodes.add(node.args[idx])
    for node in list(gm.graph.nodes):
        if node.op == "placeholder" and node not in weight_nodes:
            val = node.meta.get("val")
            if val is not None and val.ndim == 5 and val.shape[2] == 1:
                with gm.graph.inserting_after(node):
                    sq = gm.graph.call_function(torch.ops.aten.squeeze.dim, (node, 2))
                for user in list(node.users.keys()):
                    if user is not sq and not (user.op == "call_module" and "guard" in str(user.target)):
                        user.replace_input_with(node, sq)
    for node in list(gm.graph.nodes):
        if node.op == "call_function" and node.target == torch.ops.aten.pad.default and _is_causal_t1_pad(node):
            node.replace_all_uses_with(node.args[0])
            gm.graph.erase_node(node)
    w_counter = 0
    for node in list(gm.graph.nodes):
        if node.op == "call_function" and node.target == torch.ops.aten.conv3d.default:
            inp, weight = node.args[0], node.args[1]
            bias = node.args[2] if len(node.args) > 2 else None
            stride = list(node.args[3]) if len(node.args) > 3 else [1, 1, 1]
            padding = list(node.args[4]) if len(node.args) > 4 else [0, 0, 0]
            dilation = list(node.args[5]) if len(node.args) > 5 else [1, 1, 1]
            groups = int(node.args[6]) if len(node.args) > 6 else 1
            kt = int(weight.meta["val"].shape[2])
            w_const = _get_const_tensor(gm, weight)
            with gm.graph.inserting_before(node):
                if w_const is not None:
                    wname = f"_et_c2dw_{w_counter}"
                    w_counter += 1
                    w4 = w_const.detach().select(2, kt - 1).clone().contiguous()
                    _register_buf(gm, wname, w4)
                    w_sel = gm.graph.get_attr(wname)
                else:
                    w_sel = gm.graph.call_function(torch.ops.aten.select.int, (weight, 2, kt - 1))
                y4 = gm.graph.call_function(
                    torch.ops.aten.conv2d.default,
                    (inp, w_sel, bias, stride[1:], padding[1:], dilation[1:], groups),
                )
            node.replace_all_uses_with(y4)
            gm.graph.erase_node(node)
    for node in list(gm.graph.nodes):
        if node.op == "output":
            outs = node.args[0]
            if isinstance(outs, tuple):
                new_outs = []
                for o in outs:
                    if isinstance(o, torch.fx.Node):
                        with gm.graph.inserting_before(node):
                            new_outs.append(gm.graph.call_function(torch.ops.aten.unsqueeze.default, (o, 2)))
                    else:
                        new_outs.append(o)
                node.args = (tuple(new_outs),)
    gm.graph.eliminate_dead_code()
    gm.recompile()
    return True


def rewrite_aten_gm(gm):
    changed = _fold_t1_conv3d_graph(gm)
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
        new_args, args_changed = _replace_fp64_args(node.args)
        if args_changed:
            node.args = new_args
            changed = True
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
        folded_name = _try_fold_const_scalar_op(gm, node, f"_et_cf_{counter}")
        if folded_name is not None:
            counter += 1
            with gm.graph.inserting_before(node):
                rep = gm.graph.get_attr(folded_name)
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
            dims = list(range(-len(norm_shape), 0))
            with gm.graph.inserting_before(node):
                sq = gm.graph.call_function(torch.ops.aten.mul.Tensor, (x, x))
                mean = gm.graph.call_function(torch.ops.aten.mean.dim, (sq, dims, True))
                denom = gm.graph.call_function(torch.ops.aten.add.Tensor, (mean, eps_val))
                inv = gm.graph.call_function(torch.ops.aten.rsqrt.default, (denom,))
                y = gm.graph.call_function(torch.ops.aten.mul.Tensor, (x, inv))
                if weight is not None:
                    y = gm.graph.call_function(torch.ops.aten.mul.Tensor, (y, weight))
            node.replace_all_uses_with(y)
            gm.graph.erase_node(node)
            changed = True
            continue
        if tgt == torch.ops.aten.cumsum.default:
            x, dim = node.args[0], int(node.args[1])
            val = node.meta.get("val")
            if val is not None and val.ndim == 3 and dim in (1, -2):
                seq_len = int(val.shape[1])
                ch = int(val.shape[2])
                chunk = 64
                if seq_len <= chunk:
                    bname = f"_et_tril_{counter}"
                    counter += 1
                    _register_buf(gm, bname, torch.tril(torch.ones((seq_len, seq_len), dtype=val.dtype)))
                    with gm.graph.inserting_before(node):
                        tril = gm.graph.get_attr(bname)
                        rep = gm.graph.call_function(torch.ops.aten.matmul.default, (tril, x))
                else:
                    n_chunks = (seq_len + chunk - 1) // chunk
                    pad_len = n_chunks * chunk - seq_len
                    b_in = f"_et_tril_in_{counter}"
                    b_out = f"_et_tril_out_{counter}"
                    counter += 1
                    _register_buf(gm, b_in, torch.tril(torch.ones((chunk, chunk), dtype=val.dtype)))
                    _register_buf(gm, b_out, torch.tril(torch.ones((n_chunks, n_chunks), dtype=val.dtype), diagonal=-1))
                    with gm.graph.inserting_before(node):
                        tril_in = gm.graph.get_attr(b_in)
                        tril_out = gm.graph.get_attr(b_out)
                        xp = x
                        if pad_len > 0:
                            xp = gm.graph.call_function(torch.ops.aten.pad.default, (x, [0, 0, 0, pad_len]))
                        bs = int(val.shape[0])
                        xc = gm.graph.call_function(torch.ops.aten.reshape.default, (xp, [bs * n_chunks, chunk, ch]))
                        local_cs = gm.graph.call_function(torch.ops.aten.matmul.default, (tril_in, xc))
                        local_4 = gm.graph.call_function(torch.ops.aten.reshape.default, (local_cs, [bs, n_chunks, chunk, ch]))
                        totals = gm.graph.call_function(torch.ops.aten.select.int, (local_4, 2, chunk - 1))
                        prefix = gm.graph.call_function(torch.ops.aten.matmul.default, (tril_out, totals))
                        prefix_u = gm.graph.call_function(torch.ops.aten.unsqueeze.default, (prefix, 2))
                        added = gm.graph.call_function(torch.ops.aten.add.Tensor, (local_4, prefix_u))
                        flat = gm.graph.call_function(torch.ops.aten.reshape.default, (added, [bs, n_chunks * chunk, ch]))
                        rep = flat
                        if pad_len > 0:
                            rep = gm.graph.call_function(torch.ops.aten.slice.Tensor, (flat, 1, 0, seq_len))
                node.replace_all_uses_with(rep)
                gm.graph.erase_node(node)
                changed = True
                continue
        if tgt == torch.ops.aten.stack.default:
            tensors = node.args[0]
            dim = int(node.args[1]) if len(node.args) > 1 else 0
            val = node.meta.get("val")
            if val is not None and val.ndim == 5 and dim in (-1, 4):
                b, s, h, dh, k = [int(v) for v in val.shape]
                users = list(node.users.keys())
                if len(users) == 1 and users[0].target in (torch.ops.aten.flatten.using_ints, torch.ops.aten.reshape.default, torch.ops.aten.view.default):
                    u_node = users[0]
                    u_val = u_node.meta.get("val")
                    if u_val is not None and u_val.ndim == 4:
                        with gm.graph.inserting_before(node):
                            parts = [
                                gm.graph.call_function(torch.ops.aten.reshape.default, (t, [b * s, h, dh, 1]))
                                for t in tensors
                            ]
                            cat4 = gm.graph.call_function(torch.ops.aten.cat.default, (parts, -1))
                            out4 = gm.graph.call_function(torch.ops.aten.reshape.default, (cat4, [int(d) for d in u_val.shape]))
                        u_node.replace_all_uses_with(out4)
                        gm.graph.erase_node(u_node)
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
        "extra": {"strategy": "exp4_full_4d_t1_conv3d_pipeline"},
    }
