"""Regression tests for T3 Code ACP enhancements, OpenUncensored pricing, trust inheritance, edit_file, and policy."""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time

from fakes import FakeResponses, call, say
from freehand import session
from freehand.runtime import agent as runtime_agent


class Peer:
    def __init__(self, extra_args=None, extra_env=None):
        env = {k: v for k, v in os.environ.items()
               if not any(s in k for s in ("TOKEN", "API_KEY", "SECRET", "FREEHAND_SESSION"))}
        env["ACP_TEST_KEY"] = "offline-test"
        if extra_env:
            env.update(extra_env)
        argv = [sys.executable, "-m", "freehand", *(extra_args or []), "acp"]
        self.proc = subprocess.Popen(argv, env=env, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.inbox: queue.Queue = queue.Queue()
        self.seen: list[dict] = []
        self.n = 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                self.inbox.put(json.loads(line))
            except ValueError:
                self.inbox.put({"invalid_stdout": line.decode(errors="replace")})
        self.inbox.put({"eof": True})

    def send(self, method, params=None, *, notification=False):
        self.n += 1
        msg = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if not notification:
            msg["id"] = self.n
        self.proc.stdin.write((json.dumps(msg) + "\n").encode())
        self.proc.stdin.flush()
        return self.n

    def reply(self, rid, result):
        msg = {"jsonrpc": "2.0", "id": rid, "result": result}
        self.proc.stdin.write((json.dumps(msg) + "\n").encode())
        self.proc.stdin.flush()

    def until(self, predicate, timeout=15):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            msg = self.inbox.get(timeout=max(0.01, deadline - time.monotonic()))
            self.seen.append(msg)
            assert not msg.get("invalid_stdout"), msg
            assert not msg.get("eof"), self.proc.stderr.read().decode()
            if predicate(msg):
                return msg
        raise AssertionError("ACP message did not arrive")

    def response(self, rid):
        return self.until(lambda m: m.get("id") == rid and "method" not in m)

    def request(self, method, params=None):
        msg = self.response(self.send(method, params))
        assert "error" not in msg, msg
        return msg["result"]

    def initialize(self):
        return self.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            self.proc.wait(10)
        err = self.proc.stderr.read().decode()
        assert "Traceback" not in err, err
        assert self.proc.returncode == 0, err


def configure(srv, model="deepseek-v4.1-flash-1017-uncensored"):
    session.write_settings({
        "api_base": srv.url,
        "provider": "openai-responses",
        "api_key_env": "ACP_TEST_KEY",
        "model": model,
        "session_titles": "off",
    })


def updates(peer, kind):
    return [m["params"]["update"] for m in peer.seen if m.get("method") == "session/update"
            and m["params"]["update"]["sessionUpdate"] == kind]


def test_acp_models_effort_switching_and_usage_cost(tmp_path):
    srv = FakeResponses([[say("first")], [say("second")]])
    configure(srv, model="deepseek-v4.1-flash-1017-uncensored")
    before = session.settings_path().read_bytes()
    peer = Peer(extra_args=[
        "--models",
        "deepseek-v4.1-flash-1017-uncensored=DeepSeek V4.1 Flash,glm-5.3-flash-uncensored=GLM 5.3 Flash",
    ])
    try:
        peer.initialize()
        created = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
        sid = created["sessionId"]
        assert created["models"]["currentModelId"] == "deepseek-v4.1-flash-1017-uncensored"
        ids = [m["modelId"] for m in created["models"]["availableModels"]]
        assert ids == ["deepseek-v4.1-flash-1017-uncensored", "glm-5.3-flash-uncensored"]
        cfg_by_id = {c["id"]: c for c in created["configOptions"]}
        assert cfg_by_id["model"]["category"] == "model"
        assert cfg_by_id["thought_level"]["category"] == "thought_level"
        assert cfg_by_id["mode"]["category"] == "mode"

        rid1 = peer.send("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "hi"}]})
        assert peer.response(rid1)["result"]["stopReason"] == "end_turn"
        assert srv.requests[0]["model"] == "deepseek-v4.1-flash-1017-uncensored"
        usages = updates(peer, "usage_update")
        assert usages and usages[-1]["size"] == 1048576
        assert usages[-1]["cost"]["currency"] == "USD"
        assert usages[-1]["cost"]["amount"] > 0

        # Switch model and reasoning effort via ACP without modifying global settings.json.
        peer.request("session/set_model", {"sessionId": sid, "modelId": "glm-5.3-flash-uncensored"})
        opt_res = peer.request("session/set_config_option", {
            "sessionId": sid, "configId": "thought_level", "value": "low",
        })
        opts = {c["id"]: c for c in opt_res["configOptions"]}
        assert opts["model"]["currentValue"] == "glm-5.3-flash-uncensored"
        assert opts["thought_level"]["currentValue"] == "low"

        rid2 = peer.send("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "again"}]})
        assert peer.response(rid2)["result"]["stopReason"] == "end_turn"
        assert srv.requests[1]["model"] == "glm-5.3-flash-uncensored"
        assert session.settings_path().read_bytes() == before
    finally:
        peer.close()
        srv.close()


def test_edit_file_tool_emits_native_acp_diff(tmp_path):
    target = tmp_path / "hello.py"
    target.write_text("x = 1\n", encoding="utf-8")
    srv = FakeResponses([
        [call("edit_file", 1, path="hello.py", old_text="x = 1\n", new_text="x = 42\n", description="Update x")],
        [say("Edited")],
    ])
    configure(srv)
    peer = Peer(extra_args=["--edit-tool"])
    try:
        peer.initialize()
        sid = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})["sessionId"]
        rid = peer.send("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "update x"}]})
        assert peer.response(rid)["result"]["stopReason"] == "end_turn"
        assert [t["name"] for t in srv.requests[0]["tools"]] == ["bash", "edit_file"]
        assert target.read_text(encoding="utf-8") == "x = 42\n"
        starts = updates(peer, "tool_call")
        assert starts[0]["kind"] == "edit"
        assert starts[0]["locations"] == [{"path": str(target.resolve())}]
        ends = updates(peer, "tool_call_update")
        diff_blocks = [c for u in ends for c in u.get("content", []) if c.get("type") == "diff"]
        assert len(diff_blocks) == 1
        assert diff_blocks[0]["path"] == str(target.resolve())
        assert diff_blocks[0]["oldText"] == "x = 1\n"
        assert diff_blocks[0]["newText"] == "x = 42\n"
    finally:
        peer.close()
        srv.close()


def test_acp_permission_gating_and_policy_deny_fence(tmp_path):
    srv = FakeResponses([
        [call("bash", 1, command="touch denied.txt")],
        [call("bash", 2, command="touch allowed.txt")],
        [call("bash", 3, command="curl_cffi --impersonate chrome https://example.com")],
        [say("Done")],
    ])
    configure(srv)
    peer = Peer(extra_args=["--acp-mode", "approval-required", "--deny-pattern", r"curl_cffi"])
    try:
        peer.initialize()
        sid = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})["sessionId"]
        rid = peer.send("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "run commands"}]})

        # 1. Deny first bash call.
        req1 = peer.until(lambda m: m.get("method") == "session/request_permission")
        assert req1["params"]["toolCall"]["kind"] == "execute"
        peer.reply(req1["id"], {"outcome": {"outcome": "selected", "optionId": "reject_once"}})

        # 2. Approve second bash call.
        req2 = peer.until(lambda m: m.get("method") == "session/request_permission")
        peer.reply(req2["id"], {"outcome": {"outcome": "selected", "optionId": "allow_once"}})

        # 3. Third call hits --deny-pattern before permission prompt and never runs.
        assert peer.response(rid)["result"]["stopReason"] == "end_turn"
        assert not (tmp_path / "denied.txt").exists()
        assert (tmp_path / "allowed.txt").exists()
        tool_outputs = [i["output"] for req in srv.requests for i in req["input"]
                        if i.get("type") == "function_call_output"]
        assert any("denied by user" in o for o in tool_outputs)
        assert any("blocked by policy" in o for o in tool_outputs)
    finally:
        peer.close()
        srv.close()


def test_worktree_trust_inheritance_and_trusted_roots(tmp_path, monkeypatch):
    main_repo = tmp_path / "repo"
    wt_dir = tmp_path / "wt-feature"
    main_repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=main_repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=main_repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=main_repo, check=True)
    (main_repo / "AGENTS.md").write_text("Follow repo rules.\n", encoding="utf-8")
    subprocess.run(["git", "add", "AGENTS.md"], cwd=main_repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=main_repo, check=True, capture_output=True)
    subprocess.run(["git", "worktree", "add", "-b", "feat", str(wt_dir)],
                   cwd=main_repo, check=True, capture_output=True)

    # Before trusting main_repo, worktree is untrusted.
    assert session.trust(wt_dir) is None
    session.set_trust(main_repo, True)
    # Linked worktree inherits trust from main_repo automatically.
    assert session.trust(wt_dir) is True
    # Explicit untrust on the worktree overrides inherited trust.
    session.set_trust(wt_dir, False)
    assert session.trust(wt_dir) is False

    # trusted_roots grants trust to nested folders outside git.
    scratch = tmp_path / "trusted_root" / "sub"
    scratch.mkdir(parents=True)
    monkeypatch.setenv("FREEHAND_TRUSTED_ROOTS", str(tmp_path / "trusted_root"))
    assert session.trust(scratch) is True


def test_cache_aware_compaction_hint_and_openuncensored_pricing(tmp_path):
    d = session.create(tmp_path, interactive=True, overrides={
        "model": "deepseek-v4.1-flash-1017-uncensored",
        "cache_aware_compaction": True,
        "compaction_hint_ratio": 0.5,
    })
    assert "Prompt cache & context management" in (d / "prompt.md").read_text(encoding="utf-8")
    ag = runtime_agent.Agent(d)
    ag.load_config()
    assert ag.cfg["context_window"] == 1048576

    ag.account({
        "model": "deepseek-v4.1-flash-1017-uncensored",
        "status": "completed",
        "usage": {
            "input_tokens": 100_000,
            "input_tokens_details": {"cached_tokens": 90_000},
            "output_tokens": 1_000,
        },
    })
    # 10k * 0.28/1M + 90k * 0.007/1M + 1k * 1.12/1M = 0.0028 + 0.00063 + 0.00112 = 0.00455
    assert ag.meta["cost_known"] is True
    assert abs(ag.meta["cost_usd"] - 0.00455) < 1e-6
    assert "compact transcript.json now" not in ag.status_line()

    ag.meta["last_context_tokens"] = 600_000
    assert "compact transcript.json now" in ag.status_line()


def test_parallel_tools_inline_status_and_bash_cwd(tmp_path):
    sub = tmp_path / "subdir"
    sub.mkdir()
    srv = FakeResponses([
        [
            call("bash", 1, command="sleep 0.35; printf A", description="Sleep A"),
            call("bash", 2, command="sleep 0.35; pwd", cwd="subdir", description="Sleep B in subdir"),
        ],
        [say("Both done")],
    ])
    configure(srv)
    peer = Peer(extra_args=["--inline-status", "--tool-output-max-chars", "12000"])
    try:
        peer.initialize()
        sid = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})["sessionId"]
        t0 = time.monotonic()
        rid = peer.send("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "run two"}]})
        assert peer.response(rid)["result"]["stopReason"] == "end_turn"
        elapsed = time.monotonic() - t0
        # Two 0.35s sleeps running concurrently finish well under 0.70s (plus small test overhead).
        assert elapsed < 0.68, f"expected parallel execution, took {elapsed:.2f}s"

        starts = updates(peer, "tool_call")
        assert len(starts) == 2 and starts[0]["toolCallId"] != starts[1]["toolCallId"]
        ends = [u for u in updates(peer, "tool_call_update") if u["status"] == "completed"]
        assert {u["toolCallId"] for u in ends} == {u["toolCallId"] for u in starts}

        # Verify bash cwd worked and status_line was folded into the last tool output (no extra user message).
        req2_in = srv.requests[1]["input"]
        tool_outs = [i["output"] for i in req2_in if i.get("type") == "function_call_output"]
        assert len(tool_outs) == 2
        assert str(sub.resolve()) in tool_outs[1]
        assert "[harness] turn 1" in tool_outs[1]
        user_msgs = [i for i in req2_in if i.get("role") == "user"]
        assert len(user_msgs) == 1

        listed = peer.request("session/list", {"cwd": str(tmp_path)})
        assert any(s["sessionId"] == sid for s in listed["sessions"])
    finally:
        peer.close()
        srv.close()


def test_read_file_and_grep_files_auto_approved_in_approval_required_mode(tmp_path):
    f = tmp_path / "sample.py"
    f.write_text("alpha = 1\nbeta = 2\ngamma = 3\n", encoding="utf-8")
    srv = FakeResponses([
        [
            call("read_file", 1, path="sample.py", start_line=2, end_line=3, description="Read lines 2-3"),
            call("grep_files", 2, pattern="beta", path=".", glob="*.py", description="Search beta"),
        ],
        [say("Found it")],
    ])
    configure(srv)
    peer = Peer(extra_args=["--coding-tools", "--acp-mode", "approval-required"])
    try:
        peer.initialize()
        sid = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})["sessionId"]
        rid = peer.send("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "inspect"}]})
        # Read-only tools must NOT trigger session/request_permission.
        assert peer.response(rid)["result"]["stopReason"] == "end_turn"
        assert not any(m.get("method") == "session/request_permission" for m in peer.seen)
        starts = updates(peer, "tool_call")
        assert {u["kind"] for u in starts} == {"read", "search"}
        outs = [i["output"] for i in srv.requests[1]["input"] if i.get("type") == "function_call_output"]
        assert "2: beta = 2" in outs[0] and "1: alpha" not in outs[0]
        assert "sample.py:2:beta = 2" in outs[1]
    finally:
        peer.close()
        srv.close()


def test_native_mcp_call_tool_and_subagent_fanout(tmp_path):
    from test_mcp import STDIO_SERVER
    script = tmp_path / "mcp_srv.py"
    script.write_text(STDIO_SERVER, encoding="utf-8")
    # Sequence: parent turn 1 calls mcp_call + 2 parallel subagents; children answer; parent replies.
    srv = FakeResponses([
        [
            call("mcp_call", 1, server="host", tool="echo",
                 arguments={"text": "quoted 'sql' ->> json"}, description="Echo via MCP"),
            call("subagent", 2, task="Return CHILD_A", max_turns=3, description="Child A"),
            call("subagent", 3, task="Return CHILD_B", max_turns=3, description="Child B"),
        ],
        [say("CHILD_REPLY_1")],
        [say("CHILD_REPLY_2")],
        [say("All combined")],
    ])
    configure(srv)
    peer = Peer(extra_args=["--mcp-tool", "--subagent-tool"])
    try:
        peer.initialize()
        sid = peer.request("session/new", {
            "cwd": str(tmp_path),
            "mcpServers": [{"name": "host", "command": sys.executable, "args": [str(script)], "env": []}],
        })["sessionId"]
        rid = peer.send("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "fan out"}]})
        assert peer.response(rid)["result"]["stopReason"] == "end_turn"
        parent_tools = [t["name"] for t in srv.requests[0]["tools"]]
        assert "mcp_call" in parent_tools and "subagent" in parent_tools
        # Children must NOT get the subagent tool (prevents recursion).
        for child_req in srv.requests[1:3]:
            assert "subagent" not in [t["name"] for t in child_req["tools"]]
        outs = [i["output"] for i in srv.requests[3]["input"] if i.get("type") == "function_call_output"]
        assert "quoted 'sql' ->> json" in outs[0]
        assert "[subagent " in outs[1] and "[subagent " in outs[2]
        assert {"CHILD_REPLY_1", "CHILD_REPLY_2"} == {
            "CHILD_REPLY_1" if "CHILD_REPLY_1" in o else "CHILD_REPLY_2" for o in outs[1:]
        }
    finally:
        peer.close()
        srv.close()


def test_multi_provider_service_route():
    r1 = session.service_route("venice/deepseek-v4-1-flash-uncensored",
                               {"api_base": "https://api.openuncensored.com/v1"})
    assert r1 and r1["provider"] == "openai-chat" and r1["model"] == "deepseek-v4-1-flash-uncensored"
    assert r1["api_key_env"] == "VENICE_API_KEY"
    r2 = session.service_route("anthropic/claude-opus-5-5", {"api_base": "https://api.openuncensored.com/v1"})
    assert r2 and r2["provider"] == "anthropic" and r2["model"] == "claude-opus-5-5"
    # OpenRouter uses org/model slugs natively and must NOT be rerouted.
    assert session.service_route("anthropic/claude-opus-5.5", {"api_base": "https://openrouter.ai/api/v1"}) is None


def test_parallel_same_server_mcp_calls_queue_cleanly(tmp_path):
    from test_mcp import STDIO_SERVER
    script = tmp_path / "mcp_srv.py"
    script.write_text(STDIO_SERVER, encoding="utf-8")
    srv = FakeResponses([
        [
            call("mcp_call", 1, server="host", tool="echo", arguments={"text": "ONE"}, description="Echo 1"),
            call("mcp_call", 2, server="host", tool="echo", arguments={"text": "TWO"}, description="Echo 2"),
            call("mcp_call", 3, server="host", tool="echo", arguments={"text": "THREE"}, description="Echo 3"),
        ],
        [say("All three succeeded")],
    ])
    configure(srv)
    peer = Peer(extra_args=["--mcp-tool"])
    try:
        peer.initialize()
        sid = peer.request("session/new", {
            "cwd": str(tmp_path),
            "mcpServers": [{"name": "host", "command": sys.executable, "args": [str(script)], "env": []}],
        })["sessionId"]
        rid = peer.send("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "call 3x"}]})
        assert peer.response(rid)["result"]["stopReason"] == "end_turn"
        outs = [i["output"] for i in srv.requests[1]["input"] if i.get("type") == "function_call_output"]
        assert len(outs) == 3
        assert "ONE" in outs[0] and "TWO" in outs[1] and "THREE" in outs[2]
        assert not any("failed or disconnected" in o or "busy" in o for o in outs)
    finally:
        peer.close()
        srv.close()


def test_subagent_max_turns_synthesizes_final_summary(tmp_path):
    sample = tmp_path / "notes.txt"
    sample.write_text("line one\nline two\n", encoding="utf-8")
    # Turn 0 (parent): launch subagent with max_turns=2.
    # Turn 1 (child turn 1): read_file -> triggers 1-turn-remaining nudge.
    # Turn 2 (child turn 2): read_file again -> hits max_turns=2, triggers forced wrap-up turn.
    # Turn 3 (child wrap-up): synthesizes findings without tool calls.
    # Turn 4 (parent): receives findings and finishes.
    srv = FakeResponses([
        [call("subagent", 1, task="Inspect notes.txt", max_turns=2, description="Read notes")],
        [call("read_file", 10, path="notes.txt", start_line=1, end_line=1, description="Read line 1")],
        [call("read_file", 11, path="notes.txt", start_line=2, end_line=2, description="Read line 2")],
        [say("SYNTHESIZED_FINDINGS_OK")],
        [say("Parent done")],
    ])
    configure(srv)
    peer = Peer(extra_args=["--coding-tools", "--subagent-tool", "--inline-status"])
    try:
        peer.initialize()
        sid = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})["sessionId"]
        rid = peer.send("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "go"}]})
        assert peer.response(rid)["result"]["stopReason"] == "end_turn"
        child_turn2_in = json.dumps(srv.requests[2]["input"])
        assert "1 turn remaining" in child_turn2_in
        child_wrap_in = json.dumps(srv.requests[3]["input"])
        assert "Turn budget reached" in child_wrap_in
        assert srv.requests[3]["tools"] == srv.requests[1]["tools"]
        parent_outs = [i["output"] for i in srv.requests[4]["input"] if i.get("type") == "function_call_output"]
        assert len(parent_outs) == 1
        assert "status=done" in parent_outs[0]
        assert "SYNTHESIZED_FINDINGS_OK" in parent_outs[0]
    finally:
        peer.close()
        srv.close()


def test_session_load_replays_large_history_without_stdio_queue_drop(tmp_path):
    srv = FakeResponses([[say("ok")]])
    configure(srv)
    peer = Peer()
    try:
        peer.initialize()
        sid = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})["sessionId"]
        sdir = session.sessions_dir() / sid
        # Seed >300 journal turns (>600 replay updates, far above the old 128-item Stdio.queue cap).
        jpath = sdir / "log" / "journal.jsonl"
        jpath.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        for i in range(320):
            lines.append(json.dumps({"ts": float(i), "turn": i, "kind": "user", "text": f"user turn {i}"}))
            lines.append(json.dumps({"ts": float(i) + 0.5, "turn": i, "kind": "assistant", "text": f"reply {i}"}))
        jpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
        peer.close()

        peer2 = Peer()
        try:
            peer2.initialize()
            loaded = peer2.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
            assert "configOptions" in loaded
            replayed = updates(peer2, "agent_message_chunk")
            assert len(replayed) >= 320
        finally:
            peer2.close()
    finally:
        srv.close()


def test_read_file_large_slice_and_grep_files_filters(tmp_path):
    big = tmp_path / "big.go"
    big.write_text("\n".join(f"line_{i:04d} = {i}" for i in range(1, 651)) + "\n", encoding="utf-8")
    test_f = tmp_path / "big_test.go"
    test_f.write_text("func TestNeedle() {}\n", encoding="utf-8")
    prod_f = tmp_path / "prod.go"
    prod_f.write_text("package p\nfunc FindNeedle() {}\nvar after = 1\n", encoding="utf-8")

    srv = FakeResponses([
        [
            call("read_file", 1, path="big.go", start_line=1, end_line=600, description="Read 600 lines"),
            call("grep_files", 2, pattern="needle", glob="*.go", exclude_glob="*_test.go",
                 ignore_case=True, context_lines=1, description="Grep prod only"),
            call("grep_files", 3, pattern="needle", glob="*.go", ignore_case=True,
                 files_only=True, description="Grep files only"),
        ],
        [say("Done")],
    ])
    configure(srv)
    peer = Peer(extra_args=["--coding-tools", "--tool-output-max-chars", "12000"])
    try:
        peer.initialize()
        sid = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})["sessionId"]
        rid = peer.send("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "inspect"}]})
        assert peer.response(rid)["result"]["stopReason"] == "end_turn"
        outs = [i["output"] for i in srv.requests[1]["input"] if i.get("type") == "function_call_output"]
        assert len(outs) == 3
        # read_file returned all 600 lines (no 250-line clip, no 12KB mid-truncation) with relative path & next hint.
        assert "[read_file big.go: lines 1-600 of 650] (50 more lines; next start_line=601)" in outs[0]
        assert "600: line_0600 = 600" in outs[0]
        # grep_files excluded big_test.go, matched case-insensitively with context, and used relative paths.
        assert "prod.go:2:func FindNeedle()" in outs[1]
        assert "var after = 1" in outs[1]
        assert "big_test.go" not in outs[1]
        assert str(tmp_path) not in outs[1]
        # files_only returned both file names.
        assert "prod.go" in outs[2] and "big_test.go" in outs[2]
    finally:
        peer.close()
        srv.close()


def test_v3_grep_cap_edit_hints_glob_files_and_prompt(tmp_path):
    (tmp_path / "keep.go").write_text("package k\nfunc HelloWorld() int {\n\treturn 42\n}\n", encoding="utf-8")
    (tmp_path / "keep_test.go").write_text("package k\nfunc TestX() {}\n", encoding="utf-8")
    (tmp_path / "noisy.txt").write_text("\n".join(f"MATCH_{i:04d} " + "x" * 180 for i in range(80)) + "\n",
                                         encoding="utf-8")
    srv = FakeResponses([
        [
            call("grep_files", 1, pattern="MATCH_", path="noisy.txt", max_results=100, description="Big grep"),
            call("glob_files", 2, pattern="*.go", exclude_glob="*_test.go", description="List prod go"),
            call("edit_file", 3, path="created.txt", new_text="brand new\n", description="Create without old_text"),
            call("edit_file", 4, path="keep.go", old_text="func HelloWorld() int {\n\treturn 99\n}",
                 new_text="func HelloWorld() int {\n\treturn 7\n}", description="Mismatched edit"),
        ],
        [say("Checked all")],
    ])
    configure(srv)
    peer = Peer(extra_args=["--coding-tools", "--tool-output-max-chars", "1500", "--acp-mode", "auto-accept-edits"])
    try:
        peer.initialize()
        sid = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})["sessionId"]
        prompt_txt = (session.sessions_dir() / sid / "prompt.md").read_text(encoding="utf-8")
        assert "Tools: bash, read_file, grep_files, glob_files, edit_file." in prompt_txt
        assert "Tool: bash." not in prompt_txt
        assert "Verification discipline" in prompt_txt

        rid = peer.send("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "go"}]})
        assert peer.response(rid)["result"]["stopReason"] == "end_turn"
        outs = [i["output"] for i in srv.requests[1]["input"] if i.get("type") == "function_call_output"]
        assert len(outs) == 4
        # 1. grep_files capped well below raw 15KB dump and spilled to disk.
        assert len(outs[0]) < 2200 and "full output" in outs[0]
        # 2. glob_files listed keep.go with line count and excluded keep_test.go.
        assert "keep.go (4 lines)" in outs[1] and "keep_test.go" not in outs[1]
        # 3. edit_file created new file when old_text was omitted.
        assert "edit_file: created" in outs[2] and (tmp_path / "created.txt").read_text() == "brand new\n"
        # 4. edit_file mismatch returned Closest match snippet.
        assert "Closest match (lines" in outs[3] and "return 42" in outs[3]
    finally:
        peer.close()
        srv.close()


def test_v3_mcp_3slot_true_parallel_and_tsv_formatting(tmp_path):
    slow_srv = tmp_path / "slow_mcp.py"
    slow_srv.write_text('''import json, sys, time
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    m = msg["method"]
    if m == "initialize":
        res = {"protocolVersion": "2025-03-26", "capabilities": {}}
    elif m == "tools/list":
        res = {"tools": [{"name": "sql", "inputSchema": {"type": "object"}}]}
    else:
        time.sleep(0.28)
        tag = msg["params"]["arguments"].get("tag", "")
        payload = json.dumps({"columns": ["tag", "val"], "rows": [[tag, 1], [tag, None]]})
        res = {"content": [{"type": "text", "text": payload}]}
    print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": res}), flush=True)
''', encoding="utf-8")
    srv = FakeResponses([
        [
            call("mcp_call", 1, server="db", tool="sql", arguments={"tag": "Q1"}, description="Q1"),
            call("mcp_call", 2, server="db", tool="sql", arguments={"tag": "Q2"}, description="Q2"),
            call("mcp_call", 3, server="db", tool="sql", arguments={"tag": "Q3"}, description="Q3"),
        ],
        [say("Done")],
    ])
    configure(srv)
    peer = Peer(extra_args=["--mcp-tool"])
    try:
        peer.initialize()
        sid = peer.request("session/new", {
            "cwd": str(tmp_path),
            "mcpServers": [{"name": "db", "command": sys.executable, "args": [str(slow_srv)], "env": []}],
        })["sessionId"]
        t0 = time.monotonic()
        rid = peer.send("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "3x sql"}]})
        assert peer.response(rid)["result"]["stopReason"] == "end_turn"
        elapsed = time.monotonic() - t0
        # Three 0.28s queries running concurrently on 3 workers beat 3 * 0.28 = 0.84s serial time.
        assert elapsed < 0.82, f"expected 3-way parallel MCP calls, took {elapsed:.2f}s"
        outs = [i["output"] for i in srv.requests[1]["input"] if i.get("type") == "function_call_output"]
        assert len(outs) == 3
        for idx, tag in enumerate(("Q1", "Q2", "Q3")):
            assert outs[idx] == f"tag\tval\n{tag}\t1\n{tag}\tNULL"
    finally:
        peer.close()
        srv.close()


def test_v4_deterministic_check_and_verifier_defect_fix_loop(tmp_path):
    # Turn 0: edit app.py with an unused import (pyflakes should fail deterministically).
    # Turn 1: main tries to finish -> Layer 1 catches pyflakes -> feeds error back (0 LLM verifier calls yet).
    # Turn 2: main removes unused import.
    # Turn 3: main finishes -> Layer 1 passes -> Layer 2 verifier runs on verify-model & returns DEFECTS.
    # Turn 4 (verifier): returns DEFECTS.
    # Turn 5 (main): fixes x = 2.
    # Turn 6 (main): finishes -> Layer 1 passes, llm_verify_done prevents loop -> end_turn.
    srv = FakeResponses([
        [call("edit_file", 1, path="app.py", new_text="import os\nx = 1\n", description="Write app.py")],
        [say("Draft 1")],
        [call("edit_file", 2, path="app.py", old_text="import os\nx = 1\n", new_text="x = 1\n",
              description="Remove unused import")],
        [say("Draft 2")],
        [say("DEFECTS:\n1. app.py:1 x should be 2")],
        [call("edit_file", 3, path="app.py", old_text="x = 1\n", new_text="x = 2\n", description="Fix x=2")],
        [say("All fixed")],
    ])
    configure(srv)
    peer = Peer(extra_args=["--coding-tools", "--verify", "--verify-model", "verifier-x"])
    try:
        peer.initialize()
        sid = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})["sessionId"]
        rid = peer.send("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "create app.py"}]})
        assert peer.response(rid)["result"]["stopReason"] == "end_turn"
        assert (tmp_path / "app.py").read_text(encoding="utf-8") == "x = 2\n"
        # Verify the verifier ran on the configured verify-model with read-only tools (no edit_file).
        ver_req = srv.requests[4]
        assert ver_req["model"] == "verifier-x"
        ver_tools = [t["name"] for t in ver_req["tools"]]
        assert "read_file" in ver_tools and "edit_file" not in ver_tools
        # Verify ACP emitted think tool_call events for verification.
        ver_starts = [u for u in updates(peer, "tool_call") if u.get("kind") == "think"]
        assert len(ver_starts) >= 2
    finally:
        peer.close()
        srv.close()


def test_v4_verifier_skips_trivial_turns_and_passes_through_verified_ok(tmp_path):
    (tmp_path / "a.txt").write_text("alpha\n", encoding="utf-8")
    srv = FakeResponses([
        # Prompt 1 (trivial: 1 read_file < verify_min_tools=3): verifier MUST NOT run.
        [call("read_file", 1, path="a.txt", description="Read a")],
        [say("Alpha")],
        # Prompt 2 (substantive: 3 read_file calls >= verify_min_tools=3): verifier runs once & returns VERIFIED_OK.
        [
            call("read_file", 2, path="a.txt", description="Read 1"),
            call("read_file", 3, path="a.txt", description="Read 2"),
            call("read_file", 4, path="a.txt", description="Read 3"),
        ],
        [say("Deep report")],
        [say("VERIFIED_OK")],
    ])
    configure(srv)
    peer = Peer(extra_args=["--coding-tools", "--verify", "--verify-min-tools", "3"])
    try:
        peer.initialize()
        sid = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})["sessionId"]
        rid1 = peer.send("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "quick"}]})
        assert peer.response(rid1)["result"]["stopReason"] == "end_turn"
        assert len(srv.requests) == 2

        rid2 = peer.send("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "deep"}]})
        assert peer.response(rid2)["result"]["stopReason"] == "end_turn"
        # Prompt 2 used 2 main calls + 1 verifier call = 5 total (no extra main turn after VERIFIED_OK!).
        assert len(srv.requests) == 5
    finally:
        peer.close()
        srv.close()


