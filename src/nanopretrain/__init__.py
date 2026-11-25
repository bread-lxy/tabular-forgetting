"""nanoTabPFN pretraining with pinned official model and prior implementations."""

import os

# The pinned CUDA allocator reads the legacy name; retain both names for its alias warning.
_allocator_config = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", os.environ.get(
    "PYTORCH_ALLOC_CONF", "expandable_segments:True"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", _allocator_config)
os.environ.setdefault("PYTORCH_ALLOC_CONF", _allocator_config)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
