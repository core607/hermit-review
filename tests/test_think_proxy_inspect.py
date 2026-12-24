import json
from unittest.mock import patch

from tools import think_proxy as proxy


def test_prompt_report():
    payload = {"messages": [
        {"role": "system", "content": "system rules"},
        {"role": "developer", "content": [{"type": "text", "text": "开发规则"}]},
        {"role": "user", "content": "RULE_ZH_01 private question"},
        {"role": "assistant", "content": "private reply", "tool_calls": ["private args"]},
        {"role": "tool", "content": "private result"}],
        "tools": [{"type": "function", "function": {"name": "Read", "description": "read files",
                  "parameters": {"type": "object"}}}], "api_key": "private key"}
    report = proxy.prompt_report(payload)
    assert report["messages"][1]["text"] == "开发规则"
    assert report["messages"][2]["rule_probe"]
    assert report["tools"][0]["name"] == "Read"
    assert "private" not in json.dumps(report)


def test_inspection_does_not_change_request_or_log_headers():
    handler = object.__new__(proxy.Handler)
    handler.headers = {"Authorization": "private"}
    handler.path = "/chat/completions"
    handler.command = "POST"
    handler.upstream = "http://localhost"
    body = b'{ "messages": [{"role":"system","content":"marker"}] }'
    for enabled in (False, True):
        handler.inspect_prompts = enabled
        with patch.object(proxy.OPENER, "open", side_effect=OSError()), patch.object(handler, "send_error"), patch.object(proxy, "note") as log:
            handler.forward(body)
            assert proxy.OPENER.open.call_args.args[0].data == body
            assert ("marker" in str(log.call_args_list)) == enabled
            assert "private" not in str(log.call_args_list)
