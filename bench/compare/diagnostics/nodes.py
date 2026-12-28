"""Inspect the live CUDA capture graph at actual call boundaries without launching work."""

import ctypes as ct

PTR = ct.c_void_p
UINT = ct.c_uint


class Kernel(ct.Structure):
    # CUDA_KERNEL_NODE_PARAMS_v1, the unversioned Driver API entry point.
    _fields_ = [
        ("function", PTR),
        ("grid", UINT * 3),
        ("block", UINT * 3),
        ("dynamic", UINT),
        ("parameters", PTR),
        ("extra", PTR),
    ]


class Capture:
    def __init__(self, stream: int):
        self.driver = ct.CDLL("libcuda.so.1")
        self.stream = PTR(stream)
        self.graph = None
        self.seen = set()

    def invoke(self, name: str, *args) -> None:
        code = getattr(self.driver, name)(*args)
        if code:
            raise RuntimeError(f"capture {name}: CUDA driver error {code}")

    def delta(self) -> list:
        graph = PTR()
        status = ct.c_int()
        self.invoke(
            "cuStreamGetCaptureInfo_v2",
            self.stream,
            ct.byref(status),
            None,
            ct.byref(graph),
            None,
            None,
        )
        if status.value != 1 or not graph.value or self.graph not in (None, graph.value):
            raise ValueError(f"inconsistent stream capture status {status.value}")
        self.graph = graph.value
        size = ct.c_size_t()
        self.invoke("cuGraphGetNodes", graph, None, ct.byref(size))
        nodes = (PTR * size.value)()
        self.invoke("cuGraphGetNodes", graph, nodes, ct.byref(size))
        if not self.seen.issubset(nodes):
            raise ValueError("nodes disappeared during capture")
        added = []
        for key in nodes:
            if key in self.seen:
                continue
            self.seen.add(key)
            handle = PTR(key)
            kind = ct.c_int()
            self.invoke("cuGraphNodeGetType", handle, ct.byref(kind))
            row = dict(type=kind.value)
            if kind.value == 0:
                params = Kernel()
                self.invoke("cuGraphKernelNodeGetParams", handle, ct.byref(params))
                name = ct.c_char_p()
                self.invoke("cuFuncGetName", ct.byref(name), PTR(params.function))
                row.update(
                    name=name.value.decode(),
                    grid=list(params.grid),
                    block=list(params.block),
                    dynamic=params.dynamic,
                )
            added.append(row)
        return added
