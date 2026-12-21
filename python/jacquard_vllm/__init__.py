"""Opt-in vLLM worker registration. Discovery must leave CUDA untouched."""

import os
from importlib.metadata import version

_registered = False


def register() -> None:
    global _registered
    if _registered or os.environ.get("JQ_VLLM") != "1":
        return
    installed = version("vllm")
    if installed.split("+")[0] != "0.11.0":
        raise RuntimeError(f"Jacquard vLLM plugin requires 0.11.0, found {installed}")
    from .method import install

    install()
    _registered = True
