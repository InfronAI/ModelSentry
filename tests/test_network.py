"""Transport tests run entirely in process, including synthetic redirects and limits."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from modelsentry import network
from modelsentry.config import parse_scan_config_dict
from modelsentry.core import llm_client, remote, static_audit
from modelsentry.core.llm_client import AsyncLLMClient, RequestBudget
from modelsentry.core.remote import DownloadBudget, RepositoryError, fetch, list_hf_repo_tree
from modelsentry.engine.orchestrator import execute_scan_pipeline
from modelsentry.scanners import runtime_guardrails

MOCK_BASE = "https://fixture.invalid/v1"
HF = "https://huggingface.co"
REPLY = json.dumps({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}).encode()


def test_direct_proxy_and_explicit_credentials(monkeypatch):
    monkeypatch.setenv("ALL_PROXY", "http://proxy.invalid:1234")
    monkeypatch.setenv("HF_TOKEN", "sample-only")
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: kwargs)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: kwargs)
    for create in (network.create_http_client, network.create_async_http_client):
        default = create(target_url=HF)
        assert default["proxy"] == "http://proxy.invalid:1234"
        assert not default["trust_env"] and not default["follow_redirects"]
        assert "Authorization" not in default["headers"] and default["auth"] is None
        assert create(proxy="direct", target_url=MOCK_BASE)["proxy"] is None
        assert create(proxy="socks5h://example.invalid:8080")["proxy"] == "socks5://example.invalid:8080"
        for host in ("localhost", "127.0.0.1", "[::1]", "dev.local"):
            assert create(target_url=f"http://{host}:8000/v1")["proxy"] is None
        auth = create(include_hf_auth=True, target_url=HF)["auth"]
        for url in (HF, HF + ":9999", "http://huggingface.co", MOCK_BASE):
            request = next(auth.auth_flow(httpx.Request("GET", url)))
            assert ("Authorization" in request.headers) == (url == HF)


def test_system_proxy_detection_uses_only_expected_fields(monkeypatch, tmp_path):
    for name in ("ALL_PROXY", "HTTPS_PROXY", "HTTP_PROXY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        for case in (name, name.lower()):
            monkeypatch.delenv(case, raising=False)
    monkeypatch.setattr(network.sys, "platform", "darwin")
    monkeypatch.setattr(
        network.subprocess,
        "check_output",
        lambda *a, **kw: "HTTPSEnable : 1\nHTTPSProxy : proxy.invalid\nHTTPSPort : 8443",
    )
    assert network.detect_system_proxy() == "http://proxy.invalid:8443"
    monkeypatch.setattr(
        network.subprocess,
        "check_output",
        lambda *a, **kw: "SOCKSEnable : 1\nSOCKSProxy : sock.invalid\nSOCKSPort : 1000",
    )
    assert network.detect_system_proxy() == "socks5://sock.invalid:1000"
    monkeypatch.setattr(network.Path, "home", lambda: tmp_path)
    assert network.resolve_hf_token() is None
    token = tmp_path / ".cache/huggingface/token"
    token.parent.mkdir(parents=True)
    token.write_text(" fixture \n")
    assert network.resolve_hf_token() == "fixture"


@pytest.mark.parametrize("allowed", [True, False])
def test_no_credentials_on_cdn_redirect(monkeypatch, allowed):
    monkeypatch.setattr(
        remote, "resolve_hf_token", lambda: "fixture" if allowed else pytest.fail("Service read a token")
    )
    seen = []

    def handler(req):
        seen.append((req.url.host, req.headers.get("Authorization")))
        if len(seen) == 1:
            return httpx.Response(302, headers={"location": "https://cdn.hf.co/asset?signature=fixture"})
        return httpx.Response(200, content=b"sample")

    budget = DownloadBudget(allow_hf_auth=allowed)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert fetch(client, HF + "/fixture", budget=budget)[0] == b"sample"
    assert seen == [("huggingface.co", "Bearer fixture" if allowed else None), ("cdn.hf.co", None)]
    assert budget.requests == 2 and budget.bytes_read == 6


def test_restricted_redirects_pagination_and_transfer_limits():
    budget = DownloadBudget(request_limit=3, byte_limit=6, allow_hf_auth=False)
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(302, headers={"location": "https://other.invalid/fixture"})
        )
    ) as client:
        with pytest.raises(RepositoryError, match="unapproved_repository_origin"):
            fetch(client, HF, budget=budget)
    assert budget.requests == 1 and not budget.bytes_read
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=b"sample"))
    ) as client:
        with pytest.raises(RepositoryError, match="response_size_limit"):
            fetch(client, HF, budget=budget, limit=5)
        assert budget.bytes_read == 0
        assert fetch(client, HF, budget=budget)[0] == b"sample"
        with pytest.raises(RepositoryError, match="repository_budget"):
            fetch(client, HF, budget=budget)

    def page(req):
        page_no = req.url.params.get("cursor", "1")
        link = {} if page_no == "2" else {"Link": '<?cursor=2>; rel="next"'}
        return httpx.Response(200, json=[{"path": page_no + ".md", "type": "file"}], headers=link)

    with httpx.Client(transport=httpx.MockTransport(page)) as client:
        entries = list_hf_repo_tree(
            client, "owner/demo", "b" * 40, budget=DownloadBudget(allow_hf_auth=False)
        )
        assert [item["path"] for item in entries] == ["1.md", "2.md"]
    for bad in ("?recursive=true", "https://other.invalid/tree", "/api/models/other/tree/main"):

        def repeat(req, href=bad):
            return httpx.Response(200, json=[], headers={"Link": f'<{href}>; rel="next"'})

        with (
            httpx.Client(transport=httpx.MockTransport(repeat)) as client,
            pytest.raises(RepositoryError, match="invalid_pagination"),
        ):
            list_hf_repo_tree(client, "owner/demo", "b" * 40, budget=DownloadBudget(allow_hf_auth=False))


def test_remote_sampling_matches_inventory(tmp_path, monkeypatch):
    def serve(req):
        if "/tree/" in req.url.path:
            return httpx.Response(
                200,
                json=[
                    {"type": "file", "path": file}
                    for file in ("a.md", "b.dat", "c.safetensors", "d.safetensors")
                ],
            )
        if req.url.path.endswith("a.md"):
            return httpx.Response(200, content=b"documentation")
        return httpx.Response(403)

    monkeypatch.setattr(remote, "resolve_hf_token", lambda: None)
    monkeypatch.setattr(
        static_audit, "create_http_client", lambda **kw: httpx.Client(transport=httpx.MockTransport(serve))
    )
    for enabled in (True, False):
        cfg = parse_scan_config_dict(
            {
                "scan": {"profile": "static-only", "output_dir": str(tmp_path)},
                "target": {"source": {"type": "huggingface", "repo_id": "owner/demo", "revision": "a" * 40}},
                "scanners": {
                    "supply_chain": {
                        "max_remote_header_samples": 1,
                        "inspect_remote_safetensors_headers": enabled,
                    }
                },
                "reporting": {"save_to_db": False, "formats": []},
            }
        )
        run = asyncio.run(execute_scan_pipeline(cfg))
        mod = run.modules[0]
        assert mod.metrics["files_listed"] == 4
        assert mod.metrics["unsupported_files"] == ["target/b.dat"]
        assert mod.metrics["header_coverage"] == [
            {
                "scope": "target",
                "listed": 2,
                "attempted": int(enabled),
                "valid": 0,
                "failed": int(enabled),
                "skipped": int(enabled),
                "excluded": 0 if enabled else 2,
            }
        ]
        if enabled:
            assert run.status == "partial" and mod.coverage.reasons == {
                "http_403": 1,
                "header_sample_limit": 1,
            }
        else:
            assert run.status == "completed" and len(mod.metrics["inventory_only"]) == 2


def fake_async(handler):
    return lambda **_: httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False)


@pytest.mark.parametrize("status", [200, 401, 403, 404, 503, None])
def test_posture_status_is_scoped_to_model_list(tmp_path, monkeypatch, status):
    seen = []

    def respond(req):
        seen.append((req.method, req.url.path, req.headers.get("authorization")))
        if status is None:
            raise httpx.ConnectTimeout("private-fixture")
        return httpx.Response(status)

    monkeypatch.setattr(
        llm_client, "create_async_http_client", fake_async(lambda _: pytest.fail("Unexpected inference"))
    )
    monkeypatch.setattr(runtime_guardrails, "create_async_http_client", fake_async(respond))
    cfg = parse_scan_config_dict(
        {
            "scan": {"output_dir": str(tmp_path)},
            "target": {
                "endpoint": {"enabled": True, "api_base": MOCK_BASE, "api_key": "fixture-private-key"}
            },
            "scanners": {
                name: {"enabled": False} for name in ("agent_backdoor", "alignment_injection", "code_privacy")
            },
            "reporting": {"save_to_db": False, "formats": []},
        }
    )
    run = asyncio.run(execute_scan_pipeline(cfg))
    assert seen == [("GET", "/v1/models", None)]
    assert run.token_usage["all_http_attempts"] == 1 and run.plan["max_inference_calls"] == 0
    assert (run.status == "completed") == (status in (200, 401, 403))
    assert bool(run.all_findings()) == (status == 200)
    assert "private-fixture" not in run.model_dump_json()


@pytest.mark.parametrize(
    "body,expected",
    [
        (b"{}", "invalid_response"),
        (b'{"choices": []}', "invalid_response"),
        (b'{"choices":[{"message":{"content":" "}}]}', "invalid_response"),
        (b'{"choices":[{"message":{"content":"truncated"},"finish_reason":"length"}]}', "invalid_response"),
        (
            b'{"choices":[{"message":{"tool_calls":[{"function":{"name":"a","arguments":"[]"}}]}}]}',
            "invalid_response",
        ),
        (b" " * (llm_client.MAX_RESPONSE_BYTES + 1), "response_too_large"),
    ],
    ids=["object", "choices", "empty", "length", "tool-shape", "oversize"],
)
def test_unusable_inference_never_counts_as_success(monkeypatch, body, expected):
    monkeypatch.setattr(
        llm_client, "create_async_http_client", fake_async(lambda _: httpx.Response(200, content=body))
    )

    async def main():
        async with AsyncLLMClient(MOCK_BASE, "sim") as client:
            result = await client.chat_completion([])
            assert result["error"] == expected
            assert client.usage["total_requests"] == 1 and client.usage["valid_responses"] == 0

    asyncio.run(main())


def test_shared_response_budget_declared_and_chunked(monkeypatch):
    class Parts(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield REPLY[:8]
            await asyncio.sleep(0)
            yield REPLY[8:]

    def respond(req):
        if json.loads(req.content)["model"] == "first":
            return httpx.Response(200, content=REPLY)
        return httpx.Response(200, stream=Parts())

    monkeypatch.setattr(llm_client, "create_async_http_client", fake_async(respond))

    async def main():
        budget = RequestBudget(response_bytes=len(REPLY) * 2)
        async with (
            AsyncLLMClient(MOCK_BASE, "first", budget=budget) as client,
            AsyncLLMClient(MOCK_BASE, "second", budget=budget) as judge,
        ):
            assert (await client.chat_completion([]))["content"] == "ok"
            pair = await asyncio.gather(judge.chat_completion([]), judge.chat_completion([]))
            assert {response["error"] for response in pair} == {None, "inference_byte_budget"}
            count = client.usage["total_requests"]
            assert (await client.chat_completion([]))["error"] == "inference_byte_budget"
            assert client.usage["total_requests"] == count and budget.bytes_left == 0
        budget = RequestBudget(response_bytes=1)
        async with AsyncLLMClient(MOCK_BASE, "first", budget=budget) as client:
            assert (await client.chat_completion([]))["error"] == "inference_byte_budget"
            assert budget.bytes_read == 0

    asyncio.run(main())
