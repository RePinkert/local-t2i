import torch
from executorch.exir import to_edge_transform_and_lower
from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner


def export_and_lower(name, model, inputs):
    ep = torch.export.export(model, inputs)
    partitioner = VulkanPartitioner()
    edge = to_edge_transform_and_lower(ep, partitioner=[partitioner])
    et = edge.to_executorch()
    return {
        "mode": "vulkan_pte",
        "edge_manager": edge,
        "et_program": et,
        "extra": {"strategy": "baseline_default_vulkan"},
    }
