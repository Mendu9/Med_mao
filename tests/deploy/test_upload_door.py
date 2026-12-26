"""The page's server takes a file only while the report tab is on, and then only a few small ones. Tried against real
servers: the installed Streamlit and, where MAO_RELEASE_STREAMLIT names a folder with it, the release's version."""
from __future__ import annotations

import asyncio
import importlib.util
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
RELEASE = os.environ.get("MAO_RELEASE_STREAMLIT", "")
OFF_PAGE = "import streamlit as st\nfrom app import report_upload\nst.write('page')\n"
ON_PAGE = OFF_PAGE + "report_upload.ON = True\n"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _env(version: str) -> dict[str, str]:
    path = [str(ROOT)] + ([RELEASE] if version == "release" else [])
    return {**os.environ, "PYTHONPATH": os.pathsep.join(path), "PYTHONIOENCODING": "utf-8",
            "STREAMLIT_GLOBAL_DEVELOPMENT_MODE": "false"}


def _command(page: Path, port: int, *more: str) -> list[str]:
    return [sys.executable, "-m", "app.serve", "run", str(page), "--server.port", str(port), "--server.address",
            "127.0.0.1", "--server.headless", "true", "--browser.gatherUsageStats", "false", *more]


class Running:
    def __init__(self, version: str, page: Path, log: Path) -> None:
        self.port, self.log = _free_port(), log
        with log.open("wb") as out:
            self.process = subprocess.Popen(_command(page, self.port), cwd=ROOT, env=_env(version), stdout=out,
                                            stderr=subprocess.STDOUT)
        for _ in range(240):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/_stcore/health", timeout=2)
                return
            except OSError:
                if self.process.poll() is not None:
                    break
                time.sleep(0.25)
        self.stop()
        raise AssertionError(log.read_text(encoding="utf-8", errors="replace")[-2000:])

    def stop(self) -> None:
        self.process.kill()
        self.process.wait()

    def raw(self, head: str, body: bytes = b"") -> str:
        """The first line and the text of the answer to a hand-made request."""
        with socket.create_connection(("127.0.0.1", self.port), timeout=20) as s:
            s.sendall(head.replace("\n", "\r\n").encode() + b"\r\n" + body)
            return s.recv(65536).decode("utf-8", "replace")


@pytest.fixture(params=["installed", "release"])
def version(request) -> str:
    if request.param == "release" and not RELEASE:
        pytest.skip("MAO_RELEASE_STREAMLIT is not set")
    return request.param


@pytest.fixture
def start(version, tmp_path):
    started: list[Running] = []

    def _start(text: str) -> Running:
        page = tmp_path / "page.py"
        page.write_text(text, encoding="utf-8")
        started.append(Running(version, page, tmp_path / "server.log"))
        return started[-1]

    yield _start
    for server in started:
        server.stop()


class Visit:
    """One open page: its session number, its token, and a way to send a file."""

    def __init__(self, server: Running) -> None:
        self.server, self.base = server, f"http://127.0.0.1:{server.port}"

    async def open(self) -> Visit:
        import tornado.httpclient
        import tornado.websocket
        from streamlit.proto.BackMsg_pb2 import BackMsg
        from streamlit.proto.ForwardMsg_pb2 import ForwardMsg

        self.client = tornado.httpclient.AsyncHTTPClient(max_body_size=10**9)
        answer = await self.client.fetch(self.base + "/_stcore/host-config")
        cookies = answer.headers.get_list("Set-Cookie") or (
            await self.client.fetch(self.base + "/_stcore/health")).headers.get_list("Set-Cookie")
        cookie = cookies[0].split(";")[0]
        self.token = {"Cookie": cookie, "X-Xsrftoken": cookie.split("=", 1)[1]}
        self.socket = await tornado.websocket.websocket_connect(
            self.base.replace("http", "ws") + "/_stcore/stream", subprotocols=["streamlit"])
        first = BackMsg()
        first.rerun_script.query_string = ""
        await self.socket.write_message(first.SerializeToString(), binary=True)
        self.number = ""
        while True:
            message = ForwardMsg()
            message.ParseFromString(await asyncio.wait_for(self.socket.read_message(), 60))
            if message.WhichOneof("type") == "new_session":
                self.number = message.new_session.initialize.session_id
            if message.WhichOneof("type") == "script_finished":
                return self

    async def put(self, name: str, size: int, **changed) -> tuple[int, str]:
        body = (b'--xx\r\nContent-Disposition: form-data; name="f"; filename="a.pdf"\r\n'
                b"Content-Type: application/pdf\r\n\r\n" + b"x" * size + b"\r\n--xx--\r\n")
        headers = {"Content-Type": "multipart/form-data; boundary=xx", **self.token, **changed.pop("headers", {})}
        address = f"{self.base}/_stcore/upload_file/{changed.pop('session', self.number)}/{name}"
        answer = await self.client.fetch(address, method=changed.pop("method", "PUT"), body=body, headers=headers,
                                         raise_error=False, request_timeout=60, allow_nonstandard_methods=True)
        return answer.code, answer.body.decode("utf-8", "replace")


UPLOAD = "PUT /_stcore/upload_file/any/one HTTP/1.1\nHost: 127.0.0.1\nContent-Type: multipart/form-data; boundary=xx\n"


def _token(server: Running) -> str:
    with urllib.request.urlopen(f"http://127.0.0.1:{server.port}/_stcore/health", timeout=5) as answer:
        cookie = (answer.headers.get("Set-Cookie") or "").split(";")[0]
    if not cookie:
        with urllib.request.urlopen(f"http://127.0.0.1:{server.port}/_stcore/host-config", timeout=5) as answer:
            cookie = (answer.headers.get("Set-Cookie") or "").split(";")[0]
    return f"Cookie: {cookie}\nX-Xsrftoken: {cookie.split('=', 1)[1]}\n"


def test_while_off_nothing_is_taken(start) -> None:
    from tornado.iostream import StreamClosedError

    from app import serve

    server = start(OFF_PAGE)
    token = _token(server)
    # Before any page has run, and before the body has come: only the head is sent.
    for length in ("Content-Length: 5000\n", "Content-Length: 50000000\n", "Transfer-Encoding: chunked\n"):
        answer = server.raw(UPLOAD + token + length)
        assert answer.startswith("HTTP/1.1 403 ") and answer.endswith(serve.OFF), answer

    async def visit() -> None:
        one = await Visit(server).open()
        answer = server.raw(UPLOAD.replace("/any/", f"/{one.number}/") + token + "Content-Length: 5000\n")
        assert answer.startswith("HTTP/1.1 403 ") and answer.endswith(serve.OFF), answer
        try:
            assert await one.put("a", 5_000_000) == (403, serve.OFF)
        except (ConnectionError, StreamClosedError):
            pass  # the server hung up while the file was still being sent
        one.socket.close()

    asyncio.run(visit())


def test_while_on_a_few_small_files_are_taken(start) -> None:
    from app import serve

    server = start(ON_PAGE)

    async def visits() -> None:
        first = await Visit(server).open()
        assert (await first.put("a", 1000, session="nobody"))[0] == 400
        assert await first.put("big", serve.FILE_BYTES + 50_000) == (413, serve.TOO_LARGE)
        assert (await first.put("0", serve.FILE_BYTES))[0] == 204
        assert (await first.put("1", serve.FILE_BYTES))[0] == 204
        assert await first.put("2", serve.FILE_BYTES) == (429, serve.TOO_MANY)  # bytes of one visit
        assert (await first.put("2", 1000))[0] == 204
        assert await first.put("3", 1000) == (429, serve.TOO_MANY)  # files of one visit
        assert (await first.put("0", 0, method="DELETE"))[0] == 204
        assert (await first.put("3", 1000))[0] == 204
        others = [await Visit(server).open() for _ in range(3)]
        codes = [(await v.put(str(n), serve.FILE_BYTES))[0] for v in others for n in range(2)]
        assert codes == [204] * 5 + [429], codes  # the first visit still holds one large file, and the server takes six
        for v in [first, *others]:
            v.socket.close()

    asyncio.run(visits())


def test_files_on_their_way_count_too(start) -> None:
    """Uploads that are sent slowly and at the same time cannot get past the limits."""
    server = start(ON_PAGE)

    async def visit() -> None:
        one = await Visit(server).open()
        token = "".join(f"{k}: {v}\n" for k, v in one.token.items())
        head = UPLOAD.replace("/any/", f"/{one.number}/") + token + "Content-Length: 9000000\n"
        held = []
        for _ in range(2):
            s = socket.create_connection(("127.0.0.1", server.port), timeout=20)
            s.sendall(head.replace("\n", "\r\n").encode() + b"\r\n" + b"x" * 1000)
            held.append(s)
        await asyncio.sleep(1)
        assert (await one.put("late", 9_000_000))[0] == 429
        for s in held:
            s.close()
        await asyncio.sleep(1)
        assert (await one.put("late", 9_000_000))[0] == 204  # a broken upload gives its room back
        # Without a length the largest file is counted, and more than that is cut off.
        chunk = b"%x\r\n" % 1_000_000 + b"x" * 1_000_000 + b"\r\n"
        head = UPLOAD.replace("/any/", f"/{one.number}/") + token + "Transfer-Encoding: chunked\n"
        answer = server.raw(head, chunk * 12 + b"0\r\n\r\n")
        assert answer.startswith("HTTP/1.1 413 ")
        one.socket.close()

    asyncio.run(visit())


def test_no_other_address_takes_a_large_body_or_message(start) -> None:
    from tornado.websocket import WebSocketClosedError

    server = start(OFF_PAGE)
    for path in ("/", "/_stcore/health", "/media/x", "/component/x/y"):
        answer = server.raw(f"PUT {path} HTTP/1.1\nHost: 127.0.0.1\nContent-Length: 200000\n")
        assert answer == "" or answer.startswith("HTTP/1.1 400 "), (path, answer)

    async def visit() -> None:
        one = await Visit(server).open()
        try:
            await one.socket.write_message(b"x" * 1_500_000, binary=True)
        except WebSocketClosedError:
            return
        while await asyncio.wait_for(one.socket.read_message(), 20) is not None:  # None: the server closed it
            pass

    asyncio.run(visit())


def test_behind_a_proxy_the_page_opens_and_a_foreign_page_cannot(start) -> None:
    """Why start_hf.sh needs no switch for CORS: the proxy passes on the Host of the address the visitor sees."""
    server = start(OFF_PAGE)
    head = ("GET /_stcore/stream HTTP/1.1\nHost: demo.example\nUpgrade: websocket\nConnection: Upgrade\n"
            "Sec-WebSocket-Version: 13\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\nOrigin: https://{}\n")
    assert server.raw(head.format("demo.example")).startswith("HTTP/1.1 101 ")
    assert server.raw(head.format("other.example")).startswith("HTTP/1.1 403 ")


@pytest.mark.parametrize("change, said", [
    ("streamlit.__version__ = '1.99.0'", "not been tested"),
    ("server.UploadFileRequestHandler = object", "not the expected"),
    ("server.Server._create_app = lambda self: __import__('tornado.web').web.Application()", "without the guard"),
])
def test_a_changed_streamlit_does_not_start(version, tmp_path, change, said) -> None:
    page = tmp_path / "page.py"
    page.write_text(OFF_PAGE, encoding="utf-8")
    port = _free_port()
    code = ("import sys, streamlit\nfrom streamlit.web.server import server\n" + change +
            "\nfrom app import serve\nserve.main()\n")
    done = subprocess.run([sys.executable, "-c", code, *_command(page, port)[3:]], cwd=ROOT, env=_env(version),
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
    assert done.returncode != 0 and said in done.stderr, done.stderr[-1500:]


#: What stops the other server mode: 1.40.0 does not know it, later ones have it and the guard refuses.
OTHER_MODE = {"1.40.0": "No such option", "1.56.0": "without the guard"}


def test_the_other_server_mode_does_not_start(version, tmp_path) -> None:
    from importlib import metadata

    from app import serve

    assert set(OTHER_MODE) == serve.TESTED
    said = OTHER_MODE["1.40.0" if version == "release" else metadata.version("streamlit")]
    page = tmp_path / "page.py"
    page.write_text(OFF_PAGE, encoding="utf-8")
    done = subprocess.run(_command(page, _free_port(), "--server.useStarlette", "true"), cwd=ROOT,
                          env=_env(version), capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=90)
    assert done.returncode != 0 and said in done.stderr, done.stderr[-1500:]


def test_the_release_version_is_a_tested_one() -> None:
    from app import serve

    locked = re.search(r"^streamlit==(\S+)", (ROOT / "requirements.lock.txt").read_text(encoding="utf-8"), re.M)
    assert locked and locked.group(1) in serve.TESTED


def test_the_file_limit_is_the_readers() -> None:
    from app import serve
    from mao.public_search import report_reader

    assert serve.FILE_BYTES == report_reader.MAX_BYTES


def test_every_image_starts_the_page_through_the_guard() -> None:
    files = [ROOT / "Dockerfile", ROOT / "deploy/huggingface/Dockerfile", ROOT / "deploy/huggingface/start_hf.sh"]
    for file in files:
        lines = [x for x in file.read_text(encoding="utf-8").splitlines() if not x.lstrip().startswith("#")]
        text = " ".join(lines)
        assert not re.search(r'streamlit"?[\s,]+"?run', text), f"{file.name} starts Streamlit without app.serve"
        assert "enableXsrfProtection" not in text and "enableCORS" not in text, file.name
    assert "python -m app.serve run app/streamlit_app.py" in files[2].read_text(encoding="utf-8")


def test_the_space_stops_a_server_without_the_guard(monkeypatch) -> None:
    from streamlit import runtime

    path = ROOT / "deploy" / "huggingface" / "space_entrypoint.py"
    spec = importlib.util.spec_from_file_location("_space_entrypoint_under_test", path)
    space_entrypoint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(space_entrypoint)
    stopped: list[bool] = []
    monkeypatch.setattr(runtime, "exists", lambda: True)
    monkeypatch.setattr(runtime, "get_instance", lambda: SimpleNamespace(stop=lambda: stopped.append(True)))
    monkeypatch.setattr(space_entrypoint, "configure_environment", lambda: pytest.fail("went on without the guard"))
    with pytest.raises(RuntimeError, match="app.serve"):
        space_entrypoint.main()
    assert stopped == [True]
