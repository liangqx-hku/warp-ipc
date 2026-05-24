"""Helpers for choosing a usable Warp device."""

import warp as wp


def resolve_warp_device(device: str | None = None) -> str:
    """Return an available Warp device, preferring CUDA when possible."""
    if device:
        return device
    return "cuda:0" if wp.is_cuda_available() else "cpu"

