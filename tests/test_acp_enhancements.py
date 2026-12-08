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
    subprocess.run(["git", "worktree", "add", "-b", "feat", str(wt_dir)], cwd=main_repo, check=True, capture_output=True)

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
