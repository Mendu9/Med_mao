"""Start the page: ``python -m app.serve run app/streamlit_app.py [Streamlit's own options]``.

Streamlit's server takes requests with a body before any page has run and whatever the page shows. This start sets the
limits first: no address takes a body, except the one for files, and that one only while ``report_upload.ON`` is true,
with a limit for each file, each visit and the whole server. A Streamlit that this has not been tested with does not
start. A local ``streamlit run app/streamlit_app.py`` still works, without these limits: only for your own computer."""
from __future__ import annotations

import sys
from functools import partial
from typing import Any

import streamlit
import tornado.web
from streamlit.web.server import server as _server
from streamlit.web.server.upload_file_request_handler import UploadFileRequestHandler

#: The versions tests/deploy/test_upload_door.py has passed with. Add one only after running it there.
TESTED = frozenset({"1.40.0", "1.56.0"})
FILE_BYTES = 10_000_000  # report_reader.MAX_BYTES (a test holds them equal; importing it here would come too early)
VISIT_FILES, VISIT_BYTES = 3, 25_000_000
SERVER_FILES, SERVER_BYTES = 12, 60_000_000
OTHER_BODY_BYTES = 100_000
MESSAGE_BYTES = 1_000_000  # one message from a browser: a question or a click
_FORM_BYTES = 10_000  # what the browser sends around the file
_READ_AWAY_BYTES = 50_000_000  # a refused file is read to its end and dropped, or the browser never sees the answer

OFF = "This page does not take files."
TOO_LARGE = f"This file is too large. The limit is {FILE_BYTES // 1_000_000} MB."
TOO_MANY = "Too many files at the moment. Please try again later."


def _on() -> bool:
    """Read at each request. Before the first page has loaded the module there is nothing to upload to."""
    return getattr(sys.modules.get("app.report_upload"), "ON", False) is True


@tornado.web.stream_request_body
class LimitedUploads(UploadFileRequestHandler):
    """Streamlit's own upload address, which decides before the body is kept."""

    guarded = True
    _under_way: dict[LimitedUploads, tuple[str, int]] = {}  # uploads being received: visit and size

    def prepare(self) -> None:
        self._parts: list[bytes] = []
        self._size = 0
        self._refusal: tuple[int, str] | None = None
        if not _on():
            self._answer(403, OFF)
        elif self.request.method == "PUT":
            self.request.connection.set_max_body_size(_READ_AWAY_BYTES)
            self._admit(self.path_kwargs["session_id"])

    def _admit(self, visit: str) -> None:
        length = self.request.headers.get("Content-Length", "")
        size = int(length) if length.isdecimal() else FILE_BYTES + _FORM_BYTES
        if not self._is_active_session(visit):
            self._refusal = (400, "This visit has ended. Please reload the page.")
        elif size > FILE_BYTES + _FORM_BYTES:
            self._refusal = (413, TOO_LARGE)
        elif not self._room_for(visit, size):
            self._refusal = (429, TOO_MANY)
        else:
            self._under_way[self] = (visit, size)

    def _room_for(self, visit: str, size: int) -> bool:
        held = list(self._under_way.values())
        for owner, files in self._file_mgr.file_storage.copy().items():
            held += [(owner, len(file.data)) for file in list(files.values())]
        own = [n for owner, n in held if owner == visit]
        slack = _FORM_BYTES * (len(held) + 1)
        return (len(own) < VISIT_FILES and sum(own) + size <= VISIT_BYTES
                and len(held) < SERVER_FILES and sum(n for _, n in held) + size <= SERVER_BYTES + slack)

    def _answer(self, status: int, text: str) -> None:
        self.set_status(status)
        self.set_header("Content-Type", "text/plain; charset=utf-8")
        self.set_header("Connection", "close")
        self.finish(text)

    def data_received(self, chunk: bytes) -> None:
        self._size += len(chunk)
        if self._size > FILE_BYTES + _FORM_BYTES:
            self._refusal = self._refusal or (413, TOO_LARGE)
            self._release()
        if self._refusal is None:
            self._parts.append(chunk)

    def put(self, **kwargs: Any) -> None:
        if self._refusal is not None:
            self._answer(*self._refusal)
            return
        self.request.body = b"".join(self._parts)
        self._parts = []
        super().put(**kwargs)

    def on_finish(self) -> None:
        self._release()

    def on_connection_close(self) -> None:
        super().on_connection_close()
        self._release()

    def _release(self) -> None:
        self._parts = []
        self._under_way.pop(self, None)


def installed() -> bool:
    return getattr(_server.UploadFileRequestHandler, "guarded", False)


def install() -> None:
    """Put the limits into Streamlit's server, or stop the start."""
    if streamlit.__version__ not in TESTED:
        raise SystemExit(f"Streamlit {streamlit.__version__} has not been tested with app/serve.py. Not started.")
    if _server.UploadFileRequestHandler is not UploadFileRequestHandler or not callable(_server.HTTPServer):
        raise SystemExit("Streamlit's server is not the expected one. Not started.")
    create = _server.Server._create_app

    def _create_app(self: _server.Server) -> tornado.web.Application:
        app = create(self)
        if not any(rule.target is LimitedUploads for rule in app.wildcard_router.rules):
            raise SystemExit("Streamlit's server was built without the guard. Not started.")
        app.settings["websocket_max_message_size"] = MESSAGE_BYTES  # incoming only
        return app

    async def _no_other_server(self: _server.Server) -> None:
        raise SystemExit("server.useStarlette is a server mode without the guard. Not started.")

    _server.UploadFileRequestHandler = LimitedUploads
    _server.HTTPServer = partial(_server.HTTPServer, max_body_size=OTHER_BODY_BYTES)
    _server.Server._create_app = _create_app
    if hasattr(_server.Server, "_start_starlette"):
        _server.Server._start_starlette = _no_other_server


def main() -> None:
    from streamlit.web import cli

    install()
    sys.argv[0] = "streamlit"
    cli.main()


if __name__ == "__main__":
    from app.serve import main as _main  # the one module of this name, not a second copy called __main__

    _main()
