# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from torch._functorch.aot_autograd import aot_function, make_boxed_func
from torch.utils._python_dispatch import TorchDispatchMode

from torchtitan.models.common.moe.token_dispatcher import (
    LocalDispatchMetadata,
    LocalTokenDispatcher,
)
from torchtitan.ops.scatter_add import deterministic_scatter_add


class _OpRecorder(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.ops: list[object] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(func)
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "shape",
    [
        # Duplicate, unsorted row indices across D = 1, 16, 2048.
        (8, 20, 1),
        (8, 20, 16),
        (16, 32, 2048),
        # Empty routed tokens (e.g. an EP rank receiving 0 tokens).
        (8, 0, 16),
        # Zero-width hidden dim where expand(-1, 0) still has stride(1) == 0.
        (8, 5, 0),
        # Empty output and routed tensors.
        (0, 0, 16),
    ],
)
def test_row_broadcast_matches_scatter_add(
    dtype: torch.dtype, shape: tuple[int, int, int]
) -> None:
    num_tokens, num_routed, dim = shape
    g = torch.Generator().manual_seed(0)
    out_base = torch.randn(num_tokens, dim, generator=g, dtype=dtype)
    src_base = torch.randn(num_routed, dim, generator=g, dtype=dtype)
    grad_out = torch.randn(num_tokens, dim, generator=g, dtype=dtype)
    if num_tokens > 0 and num_routed > 0:
        # Include duplicates and out-of-order token indices.
        row_idx = torch.randint(0, num_tokens, (num_routed,), generator=g)
        row_idx[-1] = row_idx[0]
    else:
        row_idx = torch.zeros(num_routed, dtype=torch.int64)
    index = row_idx.reshape(-1, 1).expand(-1, dim)

    out = out_base.clone().requires_grad_(True)
    src = src_base.clone().requires_grad_(True)
    actual = deterministic_scatter_add(out, index, src)
    actual_grad_out, actual_grad_src = torch.autograd.grad(actual, (out, src), grad_out)

    ref_out = out_base.clone().requires_grad_(True)
    ref_src = src_base.clone().requires_grad_(True)
    expected = ref_out.scatter_add(dim=0, index=index, src=ref_src)
    expected_grad_out, expected_grad_src = torch.autograd.grad(
        expected, (ref_out, ref_src), grad_out
    )

    assert torch.equal(actual, expected)
    assert torch.equal(actual_grad_out, expected_grad_out)
    assert torch.equal(actual_grad_src, expected_grad_src)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("compiled", [False, True])
def test_non_broadcast_2d_index_fallback(dtype: torch.dtype, compiled: bool) -> None:
    g = torch.Generator().manual_seed(1)
    out_base = torch.randn(8, 16, generator=g, dtype=dtype)
    src_base = torch.randn(12, 16, generator=g, dtype=dtype)
    grad_out = torch.randn(8, 16, generator=g, dtype=dtype)
    # Per-element 2D indices where columns within a row select different rows.
    index = torch.randint(0, 8, (12, 16), generator=g)

    op = (
        torch.compile(deterministic_scatter_add, backend="aot_eager", fullgraph=True)
        if compiled
        else deterministic_scatter_add
    )
    out = out_base.clone().requires_grad_(True)
    src = src_base.clone().requires_grad_(True)
    actual = op(out, index, src)
    actual_grad_out, actual_grad_src = torch.autograd.grad(actual, (out, src), grad_out)

    ref_out = out_base.clone().requires_grad_(True)
    ref_src = src_base.clone().requires_grad_(True)
    expected = ref_out.scatter_add(dim=0, index=index, src=ref_src)
    expected_grad_out, expected_grad_src = torch.autograd.grad(
        expected, (ref_out, ref_src), grad_out
    )

    assert torch.equal(actual, expected)
    assert torch.equal(actual_grad_out, expected_grad_out)
    assert torch.equal(actual_grad_src, expected_grad_src)


@pytest.mark.parametrize(
    "index_fn",
    [
        lambda g: torch.randint(0, 5, (7,), generator=g).reshape(-1, 1).expand(-1, 1),
        lambda g: torch.randint(0, 5, (7,), generator=g).reshape(-1, 1).expand(-1, 6),
        lambda g: torch.randint(0, 5, (7, 6), generator=g),
    ],
)
def test_gradcheck_and_opcheck(index_fn) -> None:
    g = torch.Generator().manual_seed(2)
    index = index_fn(g)
    dim = index.shape[1]
    out = torch.randn(5, dim, generator=g, dtype=torch.float64, requires_grad=True)
    src = torch.randn(7, dim, generator=g, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda o, s: deterministic_scatter_add(o, index, s), (out, src)
    )
    torch.library.opcheck(deterministic_scatter_add, (out, index, src))


@pytest.mark.parametrize("dim", [1, 16])
def test_row_broadcast_dispatches_index_select_eager_offload_and_compile(
    dim: int,
) -> None:
    g = torch.Generator().manual_seed(3)
    out = torch.zeros(8, dim)
    row_idx = torch.randint(0, 8, (12,), generator=g)
    row_broadcast_idx = row_idx.reshape(-1, 1).expand(-1, dim)
    grad_out = torch.randn(8, dim, generator=g)

    # 1. Eager and save_on_cpu() must both run aten.index_select in backward.
    for use_cpu_offload in (False, True):
        src = torch.randn(12, dim, generator=g, requires_grad=True)
        if use_cpu_offload:
            with torch.autograd.graph.save_on_cpu():
                res = deterministic_scatter_add(out, row_broadcast_idx, src)
        else:
            res = deterministic_scatter_add(out, row_broadcast_idx, src)
        with _OpRecorder() as rec:
            res.backward(grad_out)
        assert torch.ops.aten.index_select.default in rec.ops
        assert torch.ops.aten.gather.default not in rec.ops

    # 2. torch.compile(fullgraph=True) on LocalTokenDispatcher.combine must emit
    # aten.index_select (not aten.gather) in the AOT backward graph and save a
    # 1D row index rather than an (N, D) expanded tensor.
    dispatcher = LocalTokenDispatcher(
        LocalTokenDispatcher.Config(num_experts=4, top_k=2)
    )
    bw_graphs: list[torch.fx.GraphModule] = []

    def capture_backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]):
        return aot_function(
            gm,
            fw_compiler=lambda g_fw, _: make_boxed_func(g_fw.forward),
            bw_compiler=lambda g_bw, _: (
                bw_graphs.append(g_bw),
                make_boxed_func(g_bw.forward),
            )[1],
        )

    def combine_fn(
        routed_ND: torch.Tensor,
        scores_N: torch.Tensor,
        token_indices_N: torch.Tensor,
        x_TD: torch.Tensor,
    ) -> torch.Tensor:
        metadata = LocalDispatchMetadata(
            token_indices_experts_sorted_N=token_indices_N,
            topk_scores_experts_sorted_N=scores_N,
        )
        return dispatcher.combine(routed_ND, metadata, x_TD)

    routed_ND = torch.randn(
        12, dim, generator=g, dtype=torch.bfloat16, requires_grad=True
    )
    scores_N = torch.rand(12, generator=g, requires_grad=True)
    x_TD = torch.randn(8, dim, generator=g, dtype=torch.bfloat16)
    grad_TD = torch.randn(8, dim, generator=g, dtype=torch.bfloat16)

    compiled_out = torch.compile(combine_fn, backend=capture_backend, fullgraph=True)(
        routed_ND, scores_N, row_idx, x_TD
    )
    compiled_out.backward(grad_TD)

    assert len(bw_graphs) == 1
    bw_targets = [
        node.target for node in bw_graphs[0].graph.nodes if node.op == "call_function"
    ]
    assert torch.ops.aten.index_select.default in bw_targets
    assert torch.ops.aten.gather.default not in bw_targets

    # Compare compiled outputs and grads bitwise against eager.
    eager_routed = routed_ND.detach().clone().requires_grad_(True)
    eager_scores = scores_N.detach().clone().requires_grad_(True)
    eager_out = combine_fn(eager_routed, eager_scores, row_idx, x_TD)
    eager_out.backward(grad_TD)
    assert torch.equal(compiled_out, eager_out)
    assert routed_ND.grad is not None and eager_routed.grad is not None
    assert scores_N.grad is not None and eager_scores.grad is not None
    assert torch.equal(routed_ND.grad, eager_routed.grad)
    assert torch.equal(scores_N.grad, eager_scores.grad)

    # 3. General 2D index with D > 1 must still emit aten.gather in compiled backward.
    if dim > 1:
        bw_graphs.clear()
        gen_idx = torch.randint(0, 8, (12, dim), generator=g)
        src_gen = torch.randn(12, dim, generator=g, requires_grad=True)
        compiled_gen = torch.compile(
            deterministic_scatter_add, backend=capture_backend, fullgraph=True
        )(out, gen_idx, src_gen)
        compiled_gen.backward(grad_out)
        gen_bw_targets = [
            node.target
            for node in bw_graphs[0].graph.nodes
            if node.op == "call_function"
        ]
        assert torch.ops.aten.gather.default in gen_bw_targets
        assert torch.ops.aten.index_select.default not in gen_bw_targets
