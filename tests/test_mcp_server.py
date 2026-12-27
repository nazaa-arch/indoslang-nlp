"""Unit tests for zero-dependency JSON-RPC 2.0 MCP server (v3.0.0)."""

import json

from indoslang.mcp_server import TOOLS, handle_request


def test_mcp_initialize_ping_and_tools_list():
    init_resp = handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "indoslang-mcp"

    assert handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    ping_resp = handle_request({"jsonrpc": "2.0", "id": 2, "method": "ping"})
    assert ping_resp is not None and ping_resp["result"] == {}

    list_resp = handle_request({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    assert list_resp is not None
    assert len(list_resp["result"]["tools"]) == len(TOOLS) == 5


def test_mcp_tools_call_all_five():
    cases = [
        ("normalize_indonesian_text", {"text": "gw mager bgt", "trace": True}),
        ("analyze_indonesian_affect", {"text": "tidak bagus banget sih 😡 wkwk"}),
        ("extract_live_commerce_signals", {"text": "promo gratis ongkir buruan checkout sekarang", "known_brands": ["Cap Gajah"]}),
        ("clean_asr_transcript", {"segments": ["[00:01] host: eee produknya bgs bgt"]}),
        ("evaluate_batch_quality", {"texts": ["gw mager bgt", "saya makan nasi"]}),
    ]
    for idx, (tool_name, args) in enumerate(cases, start=10):
        resp = handle_request({
            "jsonrpc": "2.0",
            "id": idx,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": args},
        })
        assert resp is not None
        assert resp["result"]["isError"] is False
        payload = json.loads(resp["result"]["content"][0]["text"])
        assert isinstance(payload, dict)

    err_resp = handle_request({
        "jsonrpc": "2.0",
        "id": 99,
        "method": "tools/call",
        "params": {"name": "nonexistent_tool", "arguments": {}},
    })
    assert err_resp is not None
    assert err_resp["result"]["isError"] is True
