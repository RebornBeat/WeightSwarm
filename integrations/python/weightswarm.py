"""WeightSwarm from Python (ctypes over the C ABI in crates/ws-ffi/include/weightswarm.h).

Lets vLLM, transformers, llama-cpp-python or any script read verified bytes of a stored model without exporting a copy:

    import weightswarm as ws
    with ws.Store() as store, store.provider("mymodel") as p:
        for name in p.tensor_names():
            info = p.tensor_info(name)
            buf = p.read_tensor(name)            # bytes, hash-verified
        head = p.read_range("model.gguf", 0, 4096)   # any byte range of a manifest file
        arr = p.tensor_numpy("blk.0.attn_q.weight")  # numpy uint8 view if numpy is installed

The shared library is found from $WEIGHTSWARM_LIB, then next to this file, then target/{release,debug} of the source tree, then the
system loader. Build it with `cargo build --release -p ws-ffi`. Errors raise WeightSwarmError carrying the status code and the message
from ws_last_error().
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
from ctypes import POINTER, Structure, c_char, c_char_p, c_int, c_size_t, c_uint32, c_uint64, c_void_p

__all__ = ["Store", "Provider", "Session", "WeightSwarmError", "Lane", "Status", "load_library"]


class Status:
    OK = 0
    INVALID_ARGUMENT = 1
    NOT_FOUND = 2
    UNAVAILABLE = 3
    INTEGRITY = 4
    DEADLINE = 5
    CANCELLED = 6
    IO = 7
    OUT_OF_RANGE = 8
    INTERNAL = 9


class Lane:
    INFERENCE = 0
    PREFETCH = 1
    BACKGROUND = 2
    SEEDING = 3


class WeightSwarmError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"weightswarm error {status}: {message}")
        self.status = status
        self.message = message


class _TensorInfo(Structure):
    _fields_ = [
        ("file_offset", c_uint64),
        ("byte_len", c_uint64),
        ("file_index", c_uint32),
        ("n_dims", c_uint32),
        ("shape", c_uint64 * 8),
        ("dtype", c_char * 32),
    ]


class _Residency(Structure):
    _fields_ = [
        ("state", c_int),
        ("total_chunks", c_uint64),
        ("in_ram", c_uint64),
        ("on_local_disk", c_uint64),
        ("in_flight", c_uint64),
    ]


def _candidates():
    env = os.environ.get("WEIGHTSWARM_LIB")
    if env:
        yield env
    here = os.path.dirname(os.path.abspath(__file__))
    names = {"linux": "libweightswarm.so", "darwin": "libweightswarm.dylib", "win32": "weightswarm.dll"}
    name = names.get(sys.platform, "libweightswarm.so")
    yield os.path.join(here, name)
    root = os.path.abspath(os.path.join(here, "..", ".."))
    for profile in ("release", "debug"):
        yield os.path.join(root, "target", profile, name)
    yield name


_LIB = None


def load_library(path: str | None = None):
    """Loads (once) and declares the C ABI."""
    global _LIB
    if _LIB is not None and path is None:
        return _LIB
    tried = []
    for cand in ([path] if path else _candidates()):
        try:
            lib = ctypes.CDLL(cand)
        except OSError as e:
            tried.append(f"{cand}: {e}")
            continue
        _declare(lib)
        _LIB = lib
        return lib
    raise OSError("libweightswarm not found; build it with `cargo build --release -p ws-ffi` or set WEIGHTSWARM_LIB.\n" + "\n".join(tried))


def _declare(lib):
    lib.ws_last_error.restype = c_char_p
    lib.ws_last_error.argtypes = []
    lib.ws_store_open.restype = c_void_p
    lib.ws_store_open.argtypes = [c_char_p]
    lib.ws_store_free.restype = None
    lib.ws_store_free.argtypes = [c_void_p]
    lib.ws_provider_open.restype = c_void_p
    lib.ws_provider_open.argtypes = [c_void_p, c_char_p, c_uint64]
    lib.ws_provider_free.restype = None
    lib.ws_provider_free.argtypes = [c_void_p]
    lib.ws_tensor_count.restype = c_uint64
    lib.ws_tensor_count.argtypes = [c_void_p]
    lib.ws_tensor_name.restype = c_int
    lib.ws_tensor_name.argtypes = [c_void_p, c_uint64, ctypes.c_char_p, c_size_t]
    lib.ws_tensor_info_get.restype = c_int
    lib.ws_tensor_info_get.argtypes = [c_void_p, c_char_p, POINTER(_TensorInfo)]
    lib.ws_tensor_read.restype = c_int
    lib.ws_tensor_read.argtypes = [c_void_p, c_char_p, c_void_p, c_size_t, c_int, c_uint64]
    lib.ws_range_read.restype = c_int
    lib.ws_range_read.argtypes = [c_void_p, c_char_p, c_uint64, c_uint64, c_void_p, c_size_t, c_int, c_uint64]
    lib.ws_tensor_residency.restype = c_int
    lib.ws_tensor_residency.argtypes = [c_void_p, c_char_p, POINTER(_Residency)]
    lib.ws_prefetch_start.restype = c_void_p
    lib.ws_prefetch_start.argtypes = [c_void_p, POINTER(c_char_p), c_size_t, c_int]
    lib.ws_prefetch_progress.restype = c_int
    lib.ws_prefetch_progress.argtypes = [c_void_p, POINTER(c_uint64), POINTER(c_uint64), POINTER(c_uint64)]
    lib.ws_prefetch_cancel.restype = None
    lib.ws_prefetch_cancel.argtypes = [c_void_p]
    lib.ws_prefetch_free.restype = None
    lib.ws_prefetch_free.argtypes = [c_void_p]
    lib.ws_provider_stats_json.restype = c_void_p
    lib.ws_provider_stats_json.argtypes = [c_void_p]
    lib.ws_manifest_json.restype = c_void_p
    lib.ws_manifest_json.argtypes = [c_void_p]
    lib.ws_recommend_config_json.restype = c_void_p
    lib.ws_recommend_config_json.argtypes = [c_void_p, c_char_p, c_char_p, c_uint32]
    lib.ws_session_begin.restype = c_void_p
    lib.ws_session_begin.argtypes = [c_void_p, c_char_p, c_uint64]
    lib.ws_session_end.restype = None
    lib.ws_session_end.argtypes = [c_void_p]
    for f in (lib.ws_session_provider, lib.ws_session_speculator, lib.ws_session_json):
        f.restype = c_void_p
        f.argtypes = [c_void_p]
    lib.ws_session_swap.restype = c_int
    lib.ws_session_swap.argtypes = [c_void_p, c_char_p, c_int]
    lib.ws_session_attach_speculator.restype = c_int
    lib.ws_session_attach_speculator.argtypes = [c_void_p, c_char_p]
    lib.ws_route_begin.restype = None
    lib.ws_route_begin.argtypes = [c_void_p, POINTER(c_uint32), c_size_t]
    lib.ws_route_stats.restype = c_int
    lib.ws_route_stats.argtypes = [c_void_p, c_uint32, POINTER(c_uint32), c_size_t, c_size_t, c_size_t]
    lib.ws_string_free.restype = None
    lib.ws_string_free.argtypes = [c_void_p]


def _check(lib, status: int):
    if status != 0:
        msg = lib.ws_last_error()
        raise WeightSwarmError(status, msg.decode("utf-8", "replace") if msg else "")


def _json(lib, p):
    if not p:
        _check(lib, Status.INTERNAL)
    try:
        return json.loads(ctypes.string_at(p).decode("utf-8"))
    finally:
        lib.ws_string_free(p)


def _b(s: str) -> bytes:
    return s.encode("utf-8")


class Store:
    """An open WeightSwarm store (`home=None` selects the default location)."""

    def __init__(self, home: str | os.PathLike | None = None):
        self._lib = load_library()
        self._h = self._lib.ws_store_open(_b(os.fspath(home)) if home is not None else None)
        if not self._h:
            _check(self._lib, Status.INTERNAL)
            raise WeightSwarmError(Status.INTERNAL, "could not open the store")

    def provider(self, reference: str, ram_budget_bytes: int = 0) -> "Provider":
        return Provider(self, reference, ram_budget_bytes)

    def recommend(self, reference: str, profile: str = "interactive", context: int = 0) -> dict:
        """How this machine should run a stored model, chosen among its stored variants (`weightswarm plan --json`)."""
        return _json(self._lib, self._lib.ws_recommend_config_json(self._h, _b(reference), _b(profile), context))

    def session(self, reference: str, ram_budget_bytes: int = 0) -> "Session":
        return Session(self, reference, ram_budget_bytes)

    def close(self):
        if self._h:
            self._lib.ws_store_free(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class Provider:
    """Verified, ranged access to one stored model. Keep the Store alive while a Provider is in use."""

    def __init__(self, store: Store, reference: str, ram_budget_bytes: int = 0, _handle=None):
        self._store = store
        self._lib = store._lib
        self._h = _handle or self._lib.ws_provider_open(store._h, _b(reference), ram_budget_bytes)
        if not self._h:
            _check(self._lib, Status.NOT_FOUND)
            raise WeightSwarmError(Status.NOT_FOUND, f"cannot open {reference!r}")

    def close(self):
        if self._h:
            self._lib.ws_provider_free(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def tensor_count(self) -> int:
        return int(self._lib.ws_tensor_count(self._h))

    def tensor_names(self):
        buf = ctypes.create_string_buffer(1024)
        for i in range(self.tensor_count()):
            _check(self._lib, self._lib.ws_tensor_name(self._h, i, buf, len(buf)))
            yield buf.value.decode("utf-8")

    def tensor_info(self, name: str) -> dict:
        out = _TensorInfo()
        _check(self._lib, self._lib.ws_tensor_info_get(self._h, _b(name), ctypes.byref(out)))
        return {
            "file_offset": out.file_offset,
            "byte_len": out.byte_len,
            "file_index": out.file_index,
            "shape": [out.shape[i] for i in range(min(out.n_dims, 8))],
            "dtype": out.dtype.decode("ascii", "replace"),
        }

    def read_tensor(self, name: str, lane: int = Lane.INFERENCE, deadline_ms: int = 0) -> bytes:
        info = self.tensor_info(name)
        buf = ctypes.create_string_buffer(info["byte_len"])
        _check(self._lib, self._lib.ws_tensor_read(self._h, _b(name), buf, info["byte_len"], lane, deadline_ms))
        return buf.raw

    def read_tensor_into(self, name: str, dst, lane: int = Lane.INFERENCE, deadline_ms: int = 0) -> None:
        """Reads straight into a writable buffer of exactly the tensor's size (a pinned staging buffer, a numpy array, a bytearray)."""
        mv = memoryview(dst).cast("B")
        ptr = (ctypes.c_char * len(mv)).from_buffer(mv)
        _check(self._lib, self._lib.ws_tensor_read(self._h, _b(name), ptr, len(mv), lane, deadline_ms))

    def tensor_numpy(self, name: str):
        import numpy as np  # optional dependency

        out = np.empty(self.tensor_info(name)["byte_len"], dtype=np.uint8)
        self.read_tensor_into(name, out)
        return out

    def read_range(self, file: str, offset: int, length: int, lane: int = Lane.INFERENCE, deadline_ms: int = 0) -> bytes:
        buf = ctypes.create_string_buffer(length)
        _check(self._lib, self._lib.ws_range_read(self._h, _b(file), offset, length, buf, length, lane, deadline_ms))
        return buf.raw

    def residency(self, name: str) -> dict:
        out = _Residency()
        _check(self._lib, self._lib.ws_tensor_residency(self._h, _b(name), ctypes.byref(out)))
        return {
            "state": ("missing", "fetching", "local", "resident")[out.state] if 0 <= out.state <= 3 else out.state,
            "total_chunks": out.total_chunks,
            "in_ram": out.in_ram,
            "on_local_disk": out.on_local_disk,
            "in_flight": out.in_flight,
        }

    def prefetch(self, names, lane: int = Lane.PREFETCH, wait: bool = False, timeout_s: float = 600.0) -> dict:
        names = list(names)
        arr = (c_char_p * len(names))(*[_b(n) for n in names])
        h = self._lib.ws_prefetch_start(self._h, arr, len(names), lane)
        if not h:
            _check(self._lib, Status.INTERNAL)
            raise WeightSwarmError(Status.INTERNAL, "prefetch did not start")
        try:
            import time

            req, done, failed = c_uint64(), c_uint64(), c_uint64()
            deadline = time.monotonic() + timeout_s
            while True:
                finished = self._lib.ws_prefetch_progress(h, ctypes.byref(req), ctypes.byref(done), ctypes.byref(failed))
                if finished or not wait or time.monotonic() > deadline:
                    break
                time.sleep(0.01)
            return {"requested": req.value, "completed": done.value, "failed": failed.value, "finished": bool(finished)}
        finally:
            self._lib.ws_prefetch_free(h)

    def stats(self) -> dict:
        return _json(self._lib, self._lib.ws_provider_stats_json(self._h))

    def manifest(self) -> dict:
        """Name, revision, license, architecture and files (`path`, `size`) of the model."""
        return _json(self._lib, self._lib.ws_manifest_json(self._h))


class Session:
    """The model an engine is running: it can be swapped, given a draft model, and told which experts were used."""

    def __init__(self, store: Store, reference: str, ram_budget_bytes: int = 0):
        self._store = store
        self._lib = store._lib
        self._h = self._lib.ws_session_begin(store._h, _b(reference), ram_budget_bytes)
        if not self._h:
            _check(self._lib, Status.NOT_FOUND)

    def close(self):
        if self._h:
            self._lib.ws_session_end(self._h)
            self._h = None

    __enter__ = Provider.__enter__
    __exit__ = Provider.__exit__
    __del__ = Provider.__del__

    def provider(self) -> Provider:
        """The current model. The provider keeps reading that model, also after a swap."""
        h = self._lib.ws_session_provider(self._h)
        if not h:
            _check(self._lib, Status.INTERNAL)
        return Provider(self._store, "", _handle=h)

    def swap(self, reference: str, warm: bool = True) -> None:
        _check(self._lib, self._lib.ws_session_swap(self._h, _b(reference), int(warm)))

    def attach_speculator(self, reference: str | None) -> None:
        r = None if reference is None else _b(reference)
        _check(self._lib, self._lib.ws_session_attach_speculator(self._h, r))

    def speculator(self) -> Provider | None:
        h = self._lib.ws_session_speculator(self._h)
        return Provider(self._store, "", _handle=h) if h else None

    def route_begin(self, tokens=()) -> None:
        t = list(tokens)
        self._lib.ws_route_begin(self._h, (c_uint32 * len(t))(*t), len(t))

    def route_stats(self, layer: int, routes, read_ahead: int = 0) -> None:
        """`routes`: for each token, the experts the router chose at `layer` (the same number for every token)."""
        routes = [list(r) for r in routes]
        width = len(routes[0]) if routes else 0
        if any(len(r) != width for r in routes):
            raise ValueError("every token needs the same number of experts")
        flat = [e for r in routes for e in r]
        arr = (c_uint32 * len(flat))(*flat)
        _check(self._lib, self._lib.ws_route_stats(self._h, layer, arr, len(routes), width, read_ahead))

    def info(self) -> dict:
        return _json(self._lib, self._lib.ws_session_json(self._h))
