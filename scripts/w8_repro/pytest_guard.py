"""Test-session guard for the reproduction's L1 and L4 runs (protocol 1.2.8 Execution order step 3; owner ruling
V-13). Load with ``pytest -p scripts.w8_repro.pytest_guard``.

The session FAILS if any test: opens a socket to a non-loopback address (TCP connect, a datagram ``sendto``, or a
gRPC channel, whose C-core sockets bypass Python); resolves a non-loopback name (``getaddrinfo``,
``gethostbyname``, ``gethostbyname_ex``); sends an HTTP request to a non-loopback
host through httpx (constructing a client, or a call a test double intercepts before a request is built, is not a
trip); loads real model weights through transformers ``from_pretrained``; constructs the query encoder
(``SentenceTransformer``); or constructs a ``QdrantClient`` connected to a server (in-process ``":memory:"`` and
local-path clients are permitted). Heavy modules are patched by an import hook when they load, so the guard never
changes import order. The guard does not see child processes; those are listed in the L3 review.
"""
from __future__ import annotations

import contextlib
import importlib.abc
import importlib.machinery
import ipaddress
import socket
import sys
from collections.abc import Callable, Iterator
from typing import Any

TRIPS: list[str] = []
_EXPECTED: list[int] = [0]
_CURRENT: list[str] = ["<collection>"]


class GuardTrip(RuntimeError):
    """A forbidden model-bearing or network operation was attempted in a guarded test session."""


def _trip(what: str) -> None:
    if not _EXPECTED[0]:
        TRIPS.append(f"{what} @ {_CURRENT[0]}")
    raise GuardTrip(what)


@contextlib.contextmanager
def expect_trip() -> Iterator[None]:
    """For the guard's own self-tests: a trip inside is expected and does not fail the session."""
    _EXPECTED[0] += 1
    try:
        yield
    finally:
        _EXPECTED[0] -= 1


def _ip_literal(host: Any) -> bool:
    try:
        ipaddress.ip_address(str(host).strip("[]"))
    except ValueError:
        return False
    return True


def _loopback_host(host: Any) -> bool:
    if host in ("localhost", "", None):
        return True
    try:
        return ipaddress.ip_address(str(host).strip("[]")).is_loopback
    except ValueError:
        return False


# --------------------------------------------------------------------------- always-on patches

_orig_connect = socket.socket.connect
_orig_connect_ex = socket.socket.connect_ex


def _guarded_connect(self: socket.socket, address: Any) -> Any:
    if self.family in (socket.AF_INET, socket.AF_INET6) and not _loopback_host(address[0]):
        _trip("socket to a non-loopback address")
    return _orig_connect(self, address)


def _guarded_connect_ex(self: socket.socket, address: Any) -> Any:
    if self.family in (socket.AF_INET, socket.AF_INET6) and not _loopback_host(address[0]):
        _trip("socket to a non-loopback address")
    return _orig_connect_ex(self, address)


def _patch_httpx() -> None:
    import httpx

    original = httpx.HTTPTransport.handle_request

    def handle_request(self: Any, request: Any) -> Any:
        if not _loopback_host(request.url.host):
            _trip("HTTP request to a non-loopback host")
        return original(self, request)

    httpx.HTTPTransport.handle_request = handle_request  # type: ignore[method-assign]
    original_async = httpx.AsyncHTTPTransport.handle_async_request

    async def handle_async_request(self: Any, request: Any) -> Any:
        if not _loopback_host(request.url.host):
            _trip("async HTTP request to a non-loopback host")
        return await original_async(self, request)

    httpx.AsyncHTTPTransport.handle_async_request = handle_async_request  # type: ignore[method-assign]


def _patch_asyncio_and_dns() -> None:
    """asyncio connections on the Windows proactor loop bypass ``socket.connect``; DNS lookups are egress too."""
    import asyncio.base_events as base_events

    original_create = base_events.BaseEventLoop.create_connection

    async def create_connection(self: Any, protocol_factory: Any, host: Any = None, *args: Any, **kwargs: Any) -> Any:
        if host is not None and not _loopback_host(host):
            _trip("asyncio connection to a non-loopback host")
        return await original_create(self, protocol_factory, host, *args, **kwargs)

    base_events.BaseEventLoop.create_connection = create_connection  # type: ignore[method-assign,assignment]
    for module_name in ("asyncio.proactor_events", "asyncio.selector_events"):
        try:
            module = __import__(module_name, fromlist=["_"])
        except ImportError:  # pragma: no cover - platform specific
            continue
        for cls_name in ("BaseProactorEventLoop", "BaseSelectorEventLoop"):
            cls = getattr(module, cls_name, None)
            if cls is None or "sock_connect" not in cls.__dict__:
                continue
            original_sock = cls.__dict__["sock_connect"]

            def make(orig: Any) -> Any:
                async def sock_connect(self: Any, sock: Any, address: Any) -> Any:
                    if isinstance(address, tuple) and not _loopback_host(address[0]):
                        _trip("asyncio socket to a non-loopback address")
                    return await orig(self, sock, address)

                return sock_connect

            cls.sock_connect = make(original_sock)
    original_getaddrinfo = socket.getaddrinfo

    def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        name = host.decode() if isinstance(host, bytes) else host
        if name is not None and not _loopback_host(name) and not _ip_literal(name):
            _trip("DNS lookup of a non-loopback host")  # an IP literal needs no lookup; its connect is guarded
        return original_getaddrinfo(host, *args, **kwargs)

    socket.getaddrinfo = getaddrinfo  # type: ignore[assignment]
    # L-6 / P-11: the legacy and reverse resolver calls bypass getaddrinfo (``getfqdn`` goes through gethostbyaddr)
    for name in ("gethostbyname", "gethostbyname_ex", "gethostbyaddr"):
        original_legacy = getattr(socket, name)

        def make_legacy(orig: Any, label: str) -> Any:
            def legacy(host: Any, *args: Any, **kwargs: Any) -> Any:
                # a reverse lookup queries DNS even for an IP literal; a forward lookup of a literal does not
                if not _loopback_host(host) and (label == "gethostbyaddr" or not _ip_literal(host)):
                    _trip(f"DNS lookup of a non-loopback host ({label})")
                return orig(host, *args, **kwargs)

            return legacy

        setattr(socket, name, make_legacy(original_legacy, name))


_orig_sendto = socket.socket.sendto


def _guarded_sendto(self: socket.socket, data: Any, *args: Any) -> Any:
    """L-6: an unconnected datagram socket sends without ``connect``."""
    address = args[-1] if args else None
    if self.family in (socket.AF_INET, socket.AF_INET6) and isinstance(address, tuple) \
            and not _loopback_host(address[0]):
        _trip("datagram to a non-loopback address")
    return _orig_sendto(self, data, *args)


_orig_sendmsg = getattr(socket.socket, "sendmsg", None)


def _guarded_sendmsg(self: socket.socket, buffers: Any, *args: Any) -> Any:
    """P-11: ``sendmsg(buffers, ancdata, flags, address)`` sends a datagram without ``connect`` too."""
    address = args[2] if len(args) >= 3 else None
    if self.family in (socket.AF_INET, socket.AF_INET6) and isinstance(address, tuple) \
            and not _loopback_host(address[0]):
        _trip("datagram to a non-loopback address")
    return _orig_sendmsg(self, buffers, *args)  # type: ignore[misc]


def _grpc_host(target: Any) -> str:
    """The host of a gRPC target such as ``host:6334``, ``dns:///host:6334``, ``ipv4:1.2.3.4:6334`` or ``[::1]:1``."""
    text = str(target)
    for scheme in ("dns:///", "dns:", "ipv4:", "ipv6:"):
        if text.startswith(scheme):
            text = text[len(scheme):]
            break
    if text.startswith("["):
        return text[1:text.index("]")]
    return text.rsplit(":", 1)[0] if text.count(":") == 1 else text


def _patch_grpc(module: Any) -> None:
    """L-6: gRPC's C-core opens its own sockets, invisible to ``socket.connect``; refuse non-loopback channels."""
    for name in ("insecure_channel", "secure_channel"):
        original = getattr(module, name, None)
        if original is None:
            continue

        def make(orig: Any, label: str) -> Any:
            def channel(target: Any, *args: Any, **kwargs: Any) -> Any:
                local_socket = str(target).startswith(("unix:", "unix-abstract:"))  # P-11: local IPC, no network
                if not local_socket and not _loopback_host(_grpc_host(target)):
                    _trip(f"gRPC channel to a non-loopback host ({label})")
                return orig(target, *args, **kwargs)

            return channel

        setattr(module, name, make(original, name))


# --------------------------------------------------------------------------- patches applied when modules load


def _refuse(name: str) -> Callable[..., Any]:
    def refused(*_args: Any, **_kwargs: Any) -> Any:
        _trip(name)

    return refused


def _patch_transformers_auto(module: Any) -> None:
    base = module._BaseAutoModelClass
    base.from_pretrained = classmethod(lambda cls, *a, **k: _trip("transformers model weights load"))


def _patch_transformers_modeling(module: Any) -> None:
    module.PreTrainedModel.from_pretrained = classmethod(lambda cls, *a, **k: _trip("transformers weights load"))


def _patch_sentence_transformers(module: Any) -> None:
    cls = getattr(module, "SentenceTransformer", None)
    if cls is not None:
        cls.__init__ = _refuse("query encoder construction")


def _patch_transformers_auto_classes(module: Any) -> None:
    """Each Auto class receives its OWN copy of ``from_pretrained`` at creation (transformers' auto_class_update),
    so patching the base class is not enough: patch every Auto model class where it is defined."""
    base = sys.modules.get("transformers.models.auto.auto_factory")
    for value in list(vars(module).values()):
        if isinstance(value, type) and base is not None and issubclass(value, base._BaseAutoModelClass):
            value.from_pretrained = classmethod(  # type: ignore[attr-defined]
                lambda cls, *a, **k: _trip("transformers model weights load"))


def _patch_qdrant(module: Any) -> None:
    original = module.QdrantClient.__init__

    def init(self: Any, location: Any = None, url: Any = None, port: Any = 6333, *args: Any, **kwargs: Any) -> None:
        in_process = location == ":memory:" or (kwargs.get("path") is not None and url is None
                                                and kwargs.get("host") is None)
        if not in_process:
            _trip("QdrantClient connected to a server")
        original(self, location, url, port, *args, **kwargs)

    module.QdrantClient.__init__ = init


_TARGETS: dict[str, Callable[[Any], None]] = {
    "transformers.models.auto.auto_factory": _patch_transformers_auto,
    "transformers.models.auto.modeling_auto": _patch_transformers_auto_classes,
    "transformers.modeling_utils": _patch_transformers_modeling,
    "sentence_transformers.SentenceTransformer": _patch_sentence_transformers,
    "sentence_transformers.sentence_transformer.model": _patch_sentence_transformers,
    "qdrant_client.qdrant_client": _patch_qdrant,
    "grpc": _patch_grpc,
    "grpc.aio": _patch_grpc,
}


class _PatchingLoader(importlib.abc.Loader):
    def __init__(self, inner: importlib.abc.Loader, patch: Callable[[Any], None]) -> None:
        self.inner = inner
        self.patch = patch

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> Any:
        return self.inner.create_module(spec)

    def exec_module(self, module: Any) -> None:
        self.inner.exec_module(module)
        self.patch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any, target: Any = None) -> importlib.machinery.ModuleSpec | None:
        patch = _TARGETS.get(fullname)
        if patch is None:
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            spec = finder.find_spec(fullname, path, target) if hasattr(finder, "find_spec") else None
            if spec is not None and spec.loader is not None:
                spec.loader = _PatchingLoader(spec.loader, patch)  # type: ignore[arg-type]
                return spec
        return None


_INSTALLED = [False]


def installed() -> bool:
    return _INSTALLED[0]


def install() -> None:
    if _INSTALLED[0]:
        return
    _INSTALLED[0] = True
    socket.socket.connect = _guarded_connect  # type: ignore[method-assign,assignment]
    socket.socket.connect_ex = _guarded_connect_ex  # type: ignore[method-assign,assignment]
    socket.socket.sendto = _guarded_sendto  # type: ignore[method-assign,assignment]
    if _orig_sendmsg is not None:  # absent on Windows
        setattr(socket.socket, "sendmsg", _guarded_sendmsg)  # noqa: B010 - absent from the Windows type stubs
    _patch_httpx()
    _patch_asyncio_and_dns()
    for name, patch in _TARGETS.items():
        if name in sys.modules:
            patch(sys.modules[name])
    sys.meta_path.insert(0, _Finder())


def pytest_configure(config: Any) -> None:
    install()


def pytest_runtest_logstart(nodeid: str, location: Any) -> None:
    _CURRENT[0] = nodeid


def pytest_sessionfinish(session: Any, exitstatus: int) -> None:
    if TRIPS:
        session.exitstatus = 3
        sys.stderr.write("\nW8 REPRODUCTION GUARD TRIPPED:\n" + "\n".join(sorted(set(TRIPS))) + "\n")


__all__ = ["TRIPS", "GuardTrip", "expect_trip", "install", "installed"]
