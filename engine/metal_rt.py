"""Minimal Metal runtime over ctypes + the Objective-C runtime (works inside
a-Shell, which has no Swift or Metal compiler). Kernels are compiled from MSL
source on the device with newLibraryWithSource:."""
import ctypes
import os
import time

import numpy as np

c_void_p, c_char_p, c_ulong, c_bool, c_double = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_ulong, ctypes.c_bool, ctypes.c_double

_objc = None
_metal = None
_MSG = None
_cache = {}


def _load():
    global _objc, _metal, _MSG
    if _objc is not None:
        return
    _objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    _objc.objc_getClass.restype = c_void_p
    _objc.objc_getClass.argtypes = [c_char_p]
    _objc.sel_registerName.restype = c_void_p
    _objc.sel_registerName.argtypes = [c_char_p]
    _objc.objc_autoreleasePoolPush.restype = c_void_p
    _objc.objc_autoreleasePoolPop.argtypes = [c_void_p]
    _MSG = ctypes.cast(_objc.objc_msgSend, c_void_p).value
    _metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    _metal.MTLCreateSystemDefaultDevice.restype = c_void_p


_sel = {}


def send(obj, sel, restype=c_void_p, argtypes=(), *args):
    key = (restype, tuple(argtypes))
    fn = _cache.get(key)
    if fn is None:
        fn = ctypes.CFUNCTYPE(restype, c_void_p, c_void_p, *argtypes)(_MSG)
        _cache[key] = fn
    s = _sel.get(sel)
    if s is None:
        s = _sel[sel] = _objc.sel_registerName(sel.encode())
    return fn(obj, s, *args)


def nsstr(s):
    return send(_objc.objc_getClass(b"NSString"), "stringWithUTF8String:", c_void_p, [c_char_p], s.encode())


def pystr(ns):
    return send(ns, "UTF8String", c_char_p).decode() if ns else None


class MTLSize(ctypes.Structure):
    _fields_ = [("width", c_ulong), ("height", c_ulong), ("depth", c_ulong)]


class MVArgs(ctypes.Structure):
    _fields_ = [("rows", ctypes.c_uint32), ("cols", ctypes.c_uint32), ("row_bytes", ctypes.c_uint32), ("n", ctypes.c_uint32)]


class Buffer:
    __slots__ = ("id", "ptr", "length")

    def __init__(self, bid, length):
        self.id = bid
        self.length = length
        self.ptr = send(bid, "contents", c_void_p)

    def view(self, dtype=np.float32, count=None, offset=0):
        dt = np.dtype(dtype)
        count = (self.length - offset) // dt.itemsize if count is None else count
        raw = (ctypes.c_char * (count * dt.itemsize)).from_address(self.ptr + offset)
        return np.frombuffer(raw, dtype=dt, count=count)

    def memview(self, offset, n):
        return memoryview((ctypes.c_char * n).from_address(self.ptr + offset)).cast("B")

    def release(self):
        if self.id:
            send(self.id, "release", None)
            self.id = None


class GPU:
    def __init__(self, source):
        _load()
        self.pool = _objc.objc_autoreleasePoolPush()
        self.dev = _metal.MTLCreateSystemDefaultDevice()
        if not self.dev:
            raise RuntimeError("no Metal device")
        self.queue = send(self.dev, "newCommandQueue")
        err = c_void_p(0)
        t0 = time.perf_counter()
        self.lib = send(self.dev, "newLibraryWithSource:options:error:", c_void_p,
                        [c_void_p, c_void_p, ctypes.POINTER(c_void_p)], nsstr(source), None, ctypes.byref(err))
        self.compile_s = time.perf_counter() - t0
        if not self.lib:
            raise RuntimeError("MSL compile failed: " + str(pystr(send(err.value, "localizedDescription"))))
        self.pipes = {}
        self.name = pystr(send(self.dev, "name"))
        self.gpu_s = 0.0        # wall time spent waiting in end()
        self.gpu_exec_s = 0.0   # GPU execution time (GPUEndTime - GPUStartTime) of every command buffer
        self.syncs = 0
        self.profile = None     # dict kernel -> [count, gpu seconds] when profiling (one cb per dispatch)

    def pipe(self, name):
        p = self.pipes.get(name)
        if p is None:
            fn = send(self.lib, "newFunctionWithName:", c_void_p, [c_void_p], nsstr(name))
            if not fn:
                raise RuntimeError(f"kernel {name} not found")
            err = c_void_p(0)
            p = send(self.dev, "newComputePipelineStateWithFunction:error:", c_void_p,
                     [c_void_p, ctypes.POINTER(c_void_p)], fn, ctypes.byref(err))
            if not p:
                raise RuntimeError(f"pipeline {name}: {pystr(send(err.value, 'localizedDescription'))}")
            self.pipes[name] = p
        return p

    def buffer(self, nbytes):
        b = send(self.dev, "newBufferWithLength:options:", c_void_p, [c_ulong, c_ulong], max(16, nbytes), 0)
        if not b:
            raise MemoryError(f"MTLBuffer of {nbytes} bytes")
        return Buffer(b, max(16, nbytes))

    # ------------------------------------------------------------ encoding
    def begin(self):
        cb = send(self.queue, "commandBuffer")
        enc = send(cb, "computeCommandEncoder")
        return cb, enc

    def dispatch(self, enc, kernel, buffers, params, groups, tg):
        """buffers: list of (Buffer, offset); params: list of (index, ctypes obj)."""
        if self.profile is not None:
            # profiling: run this dispatch alone in its own command buffer and time it. The caller's
            # encoder stays empty, so program order is preserved.
            cb2 = send(self.queue, "commandBuffer")
            enc2 = send(cb2, "computeCommandEncoder")
            prof, self.profile = self.profile, None
            self.dispatch(enc2, kernel, buffers, params, groups, tg)
            self.profile = prof
            send(enc2, "endEncoding", None)
            send(cb2, "commit", None)
            send(cb2, "waitUntilCompleted", None)
            dt = send(cb2, "GPUEndTime", c_double) - send(cb2, "GPUStartTime", c_double)
            e = prof.setdefault(kernel, [0, 0.0])
            e[0] += 1
            e[1] += dt
            return
        send(enc, "setComputePipelineState:", None, [c_void_p], self.pipe(kernel))
        for i, bo in enumerate(buffers):
            if bo is None:                       # slot taken by setBytes
                continue
            b, off = bo
            send(enc, "setBuffer:offset:atIndex:", None, [c_void_p, c_ulong, c_ulong], b.id, off, i)
        for idx, obj in params:
            send(enc, "setBytes:length:atIndex:", None, [c_void_p, c_ulong, c_ulong],
                 ctypes.addressof(obj), ctypes.sizeof(obj), idx)
        send(enc, "dispatchThreadgroups:threadsPerThreadgroup:", None, [MTLSize, MTLSize], MTLSize(*groups), MTLSize(*tg))

    def end(self, cb, enc):
        send(enc, "endEncoding", None)
        t0 = time.perf_counter()
        send(cb, "commit", None)
        send(cb, "waitUntilCompleted", None)
        self.gpu_s += time.perf_counter() - t0
        self.syncs += 1
        err = send(cb, "error")
        if err:
            raise RuntimeError(pystr(send(err, "localizedDescription")))
        self.gpu_exec_s += send(cb, "GPUEndTime", c_double) - send(cb, "GPUStartTime", c_double)


def kernel_source(kernels_dir):
    parts = ["#include <metal_stdlib>\nusing namespace metal;\n"]
    for name in ("Qwen4QuantTables.metal", "Qwen4MatVec.metal"):
        parts.append(open(os.path.join(kernels_dir, name)).read())
    return "\n".join(parts)
