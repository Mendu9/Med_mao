"""Self-tests of the test-session guard (protocol 1.2.8 test (i); owner ruling V-13; W-9 interpretation: this
self-test may construct an in-process QdrantClient(":memory:"))."""
from __future__ import annotations

import socket

import httpx
import pytest

from scripts.w8_repro import pytest_guard as G


@pytest.fixture(autouse=True)
def _installed() -> None:
    G.install()


def test_a_non_loopback_socket_trips() -> None:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with G.expect_trip(), pytest.raises(G.GuardTrip):
            s.connect(("203.0.113.7", 443))
    finally:
        s.close()


def test_a_real_http_request_to_a_non_loopback_host_trips() -> None:
    with G.expect_trip(), httpx.Client() as client, pytest.raises(G.GuardTrip):
        client.get("https://api.groq.com/openai/v1/models")


def test_constructing_a_groq_client_or_an_intercepted_call_does_not_trip(monkeypatch) -> None:
    import groq
    import groq.resources.chat.completions as completions

    before = list(G.TRIPS)
    client = groq.Groq(api_key="test-key")
    monkeypatch.setattr(completions.Completions, "create", lambda self, **kw: "intercepted")
    assert client.chat.completions.create(model="m", messages=[]) == "intercepted"
    assert G.TRIPS == before


def test_a_server_connected_qdrant_client_trips_and_in_process_does_not() -> None:
    from qdrant_client import QdrantClient

    before = list(G.TRIPS)
    memory = QdrantClient(":memory:")
    memory.close()
    assert G.TRIPS == before
    with G.expect_trip(), pytest.raises(G.GuardTrip):
        QdrantClient(url="http://203.0.113.7:6333")


def test_real_model_weights_or_the_encoder_cannot_load() -> None:
    from transformers import AutoModelForCausalLM

    with G.expect_trip(), pytest.raises(G.GuardTrip):
        AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B")
    from sentence_transformers import SentenceTransformer

    with G.expect_trip(), pytest.raises(G.GuardTrip):
        SentenceTransformer("any-model")


def test_async_and_dns_egress_trips() -> None:
    import asyncio

    with G.expect_trip(), pytest.raises(G.GuardTrip):
        socket.getaddrinfo("api.groq.com", 443)
    socket.getaddrinfo("localhost", 80)                                # loopback resolution is fine

    async def connect() -> None:
        await asyncio.get_running_loop().create_connection(asyncio.Protocol, "203.0.113.7", 443)

    with G.expect_trip(), pytest.raises(G.GuardTrip):
        asyncio.run(connect())

    async def async_http() -> None:
        async with httpx.AsyncClient() as client:
            await client.get("https://api.groq.com/openai/v1/models")

    with G.expect_trip(), pytest.raises(G.GuardTrip):
        asyncio.run(async_http())
