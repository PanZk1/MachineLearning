"""Capture real spatial self-attention without changing the official source."""

from contextlib import contextmanager

import torch


@contextmanager
def capture_spatial_attention(encoder):
    """Request per-head weights at the actual MHA calls, including pre-norm.

    The fused TransformerEncoder eval path can bypass Python hooks, so disable
    that optimization temporarily. Use only in eval/no-grad diagnostics.
    Each entry has shape [batch, heads, query_sensor, key_sensor].
    """
    captured = []
    handles = []
    previous = torch.backends.mha.get_fastpath_enabled()

    def request_weights(module, args, kwargs):
        kwargs = dict(kwargs)
        kwargs.update(need_weights=True, average_attn_weights=False)
        return args, kwargs

    def record(module, args, output):
        if output[1] is None:
            raise RuntimeError("Spatial attention weights were not returned")
        captured.append(output[1].detach().cpu())

    try:
        torch.backends.mha.set_fastpath_enabled(False)
        for layer in encoder.layers:
            handles.append(layer.self_attn.register_forward_pre_hook(request_weights, with_kwargs=True))
            handles.append(layer.self_attn.register_forward_hook(record))
        yield captured
    finally:
        for handle in handles:
            handle.remove()
        torch.backends.mha.set_fastpath_enabled(previous)
