"""ACP v1 over newline-delimited JSON-RPC on stdio; no changes to the agent's tools or loop."""
from __future__ import annotations

import base64
import binascii
import contextlib
import json
import os
import queue
import re
import select
import signal
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from freehand import __version__, acp_mcp, control, mcp, session
from freehand.runtime.agent import image_part

MAX_BYTES = 16 * 1024 * 1024

ACP_MODES: tuple[dict[str, str], ...] = (
    {"id": "full-access", "name": "Full access", "description": "Run bash and edits without approval prompts."},
    {"id": "auto-accept-edits", "name": "Auto-accept edits",
     "description": "Run edit_file automatically; request permission for bash."},
    {"id": "approval-required", "name": "Approval required",
     "description": "Request permission before running bash or edit_file."},
)
ACP_MODE_IDS = {m["id"] for m in ACP_MODES}


def _parse_models_spec(raw: Any) -> list[dict[str, str]]:
    """Parse model specs from config list or comma-separated `slug` / `slug=Name` string."""
    items: list[Any] = []
    if isinstance(raw, str):
        items = [part.strip() for part in raw.split(",") if part.strip()]
    elif isinstance(raw, list):
        items = raw
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in items:
        if isinstance(item, dict):
            mid = str(item.get("modelId") or item.get("id") or item.get("slug") or "").strip()
            name = str(item.get("name") or mid).strip()
        elif isinstance(item, str):
            if "=" in item:
                mid, name = (p.strip() for p in item.split("=", 1))
            else:
                mid = name = item.strip()
        else:
            continue
        if mid and mid not in seen:
            seen.add(mid)
            out.append({"modelId": mid, "name": name or mid})
    return out


class RpcError(Exception):
    def __init__(self, code: int, message: str):
        self.code, self.message = code, message


def string(obj: dict[str, Any], key: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value or "\x00" in value:
        raise RpcError(-32602, f"{key} must be a nonempty string.")
    return value


def content(blocks: Any) -> tuple[str, list[tuple[str, bytes]]]:
    if not isinstance(blocks, list) or not blocks:
        raise RpcError(-32602, "prompt must be a nonempty list of content blocks.")
    texts, images = [], []
    for block in blocks:
        if not isinstance(block, dict):
            raise RpcError(-32602, "Content blocks must be objects.")
        kind = block.get("type")
        if kind == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise RpcError(-32602, "Text content must be a string.")
            texts.append(text)
        elif kind == "resource_link":
            texts.append(f"{string(block, 'name')}: {string(block, 'uri')}")
        elif kind in ("image", "resource"):
            resource = block if kind == "image" else block.get("resource")
            if not isinstance(resource, dict):
                raise RpcError(-32602, "resource must be an object.")
            label = "image" if kind == "image" else string(resource, "uri")
            if kind == "resource" and isinstance(resource.get("text"), str):
                texts.append(f"{label}:\n{resource['text']}")
                continue
            try:
                data = base64.b64decode(string(resource, "data" if kind == "image" else "blob"), validate=True)
            except (ValueError, binascii.Error):
                raise RpcError(-32602, "Invalid base64 content.") from None
            mime = resource.get("mimeType", "")
            if isinstance(mime, str) and mime.startswith("image/"):
                part = image_part(data)
                if not part or not part["image_url"].startswith(f"data:{mime};"):
                    raise RpcError(-32602, "Unsupported image format or mismatched MIME type.")
                images.append((label, data))
            elif kind == "resource":
                try:
                    texts.append(f"{label}:\n{data.decode('utf-8')}")
                except UnicodeDecodeError:
                    raise RpcError(-32602, "Binary resources other than images are not supported.") from None
            else:
                raise RpcError(-32602, "Image content requires a supported image MIME type.")
        else:
            raise RpcError(-32602, "Unsupported prompt content type.")
    text = "\n\n".join(texts)
    if len(images) > control.IMAGES_MAX or not (text.strip() or images):
        raise RpcError(-32602, "The prompt is empty or contains too many images (maximum 8).")
    return text, images


class Conversation:
    def __init__(self, ctl: control.Controller, broker: acp_mcp.Broker, write: Callable[[dict], None],
                 request_client: Callable[[str, dict[str, Any], threading.Event], dict[str, Any] | None] | None = None):
        self.ctl, self.broker, self.write = ctl, broker, write
        self._request_client = request_client
        self.lock = threading.RLock()
        self.active = False
        self.cancelled = False
        self.cancel_done = threading.Event()
        self.cancel_done.set()
        self._perm_cancel = threading.Event()
        self.status = "error"
        self.tools_by_call: dict[str, tuple[str, str]] = {}
        self._last_tool_key: str | None = None
        self.finished: threading.Thread | None = None
        self.allowed_tools: set[str] = set()
        self._extra_models: list[dict[str, str]] = []
        self._selected_model_id: str | None = None
        agent = getattr(ctl, "agent", None)
        cfg = agent.cfg if agent is not None else {}
        init_mode = str(cfg.get("acp_mode") or os.environ.get("FREEHAND_ACP_MODE") or "full-access").strip()
        self.mode = init_mode if init_mode in ACP_MODE_IDS else "full-access"
        if agent is not None and request_client is not None:
            agent.pre_tool_hook = self._approve_tool
        ctl.listeners.append(self.event)

    def _cfg(self) -> dict[str, Any]:
        agent = getattr(self.ctl, "agent", None)
        return agent.cfg if agent is not None else {}

    def _current_model(self) -> str:
        if self._selected_model_id:
            return self._selected_model_id
        pending = getattr(self.ctl, "pending", {})
        return str(pending.get("model") or self._cfg().get("model") or "default")

    def _current_effort(self) -> str:
        pending = getattr(self.ctl, "pending", {})
        return str(pending.get("reasoning_effort") or self._cfg().get("reasoning_effort") or "")

    def available_models(self) -> list[dict[str, str]]:
        cfg = self._cfg()
        cur = self._current_model()
        models: list[dict[str, str]] = []
        seen: set[str] = set()

        def add(entries: list[dict[str, str]]) -> None:
            for e in entries:
                if e["modelId"] not in seen:
                    seen.add(e["modelId"])
                    models.append(e)

        add(_parse_models_spec(cfg.get("acp_models")))
        add(_parse_models_spec(os.environ.get("FREEHAND_ACP_MODELS", "")))
        add(self._extra_models)
        if cur and cur not in seen:
            models.insert(0, {"modelId": cur, "name": cur})
        return models

    def models_state(self) -> dict[str, Any]:
        return {"currentModelId": self._current_model(), "availableModels": self.available_models()}

    def modes_state(self) -> dict[str, Any]:
        return {"currentModeId": self.mode, "availableModes": [dict(m) for m in ACP_MODES]}

    def config_options(self) -> list[dict[str, Any]]:
        cfg = self._cfg()
        cur_model = self._current_model()
        models = self.available_models()
        opts: list[dict[str, Any]] = [
            {
                "id": "model",
                "name": "Model",
                "category": "model",
                "type": "select",
                "currentValue": cur_model,
                "options": [{"value": m["modelId"], "name": m["name"]} for m in models],
            }
        ]
        efforts = session.model_efforts(cfg, cur_model) if cfg else []
        if efforts:
            cur_eff = self._current_effort()
            if cur_eff not in efforts:
                cur_eff = str(session.fit_effort(cur_eff, efforts) or efforts[0])
            opts.append({
                "id": "thought_level",
                "name": "Reasoning effort",
                "category": "thought_level",
                "type": "select",
                "currentValue": cur_eff,
                "options": [{"value": e, "name": e} for e in efforts],
            })
        opts.append({
            "id": "mode",
            "name": "Permissions",
            "category": "mode",
            "type": "select",
            "currentValue": self.mode,
            "options": [{"value": m["id"], "name": m["name"], "description": m["description"]} for m in ACP_MODES],
        })
        return opts

    def set_model(self, model_id: str) -> None:
        if model_id not in {m["modelId"] for m in self.available_models()}:
            self._extra_models.append({"modelId": model_id, "name": model_id})
        self.ctl.configure("model", model_id, persist_global=False)
        self._selected_model_id = model_id
        self.update(sessionUpdate="config_option_update", configOptions=self.config_options())

    def set_effort(self, effort: str) -> None:
        self.ctl.configure("reasoning_effort", effort, persist_global=False)
        self.update(sessionUpdate="config_option_update", configOptions=self.config_options())

    def set_mode(self, mode_id: str) -> None:
        if mode_id not in ACP_MODE_IDS:
            raise RpcError(-32602, f"Unknown mode: {mode_id}")
        with self.lock:
            self.mode = mode_id
            if mode_id != "full-access":
                self.allowed_tools.clear()
        self.update(sessionUpdate="current_mode_update", currentModeId=mode_id)
        self.update(sessionUpdate="config_option_update", configOptions=self.config_options())

    def _needs_permission(self, tool_name: str) -> bool:
        if tool_name in ("read_file", "grep_files", "glob_files"):
            return False
        if self.mode == "full-access" or tool_name in self.allowed_tools:
            return False
        if self.mode == "auto-accept-edits" and tool_name == "edit_file":
            return False
        return True

    def _tool_kind(self, name: str) -> str:
        return {
            "bash": "execute",
            "edit_file": "edit",
            "read_file": "read",
            "grep_files": "search",
            "glob_files": "search",
            "mcp_call": "fetch",
            "subagent": "think",
            "verify": "think",
        }.get(name, "other")

    def _ask_permission(self, tool_name: str, title: str, kind: str, raw_input: dict[str, Any],
                        call_id: str = "") -> str | None:
        if not self._needs_permission(tool_name) or self._request_client is None:
            return None
        with self.lock:
            pair = self.tools_by_call.get(call_id) or (
                self.tools_by_call.get(self._last_tool_key) if self._last_tool_key else None)
            tool_call_id = pair[0] if pair else uuid.uuid4().hex
        params = {
            "sessionId": self.ctl.dir.name,
            "toolCall": {
                "toolCallId": tool_call_id,
                "title": title,
                "kind": kind,
                "status": "pending",
                "rawInput": raw_input,
            },
            "options": [
                {"optionId": "allow_once", "name": "Allow once", "kind": "allow_once"},
                {"optionId": "allow_always", "name": f"Allow {tool_name} in session", "kind": "allow_always"},
                {"optionId": "reject_once", "name": "Reject", "kind": "reject_once"},
            ],
        }
        res = self._request_client("session/request_permission", params, self._perm_cancel)
        if not isinstance(res, dict):
            return "cancelled before permission was granted"
        outcome = res.get("outcome")
        if not isinstance(outcome, dict) or outcome.get("outcome") != "selected":
            return "denied or cancelled by user"
        choice = outcome.get("optionId")
        if choice == "allow_always":
            with self.lock:
                self.allowed_tools.add(tool_name)
            return None
        if choice == "allow_once":
            return None
        return "denied by user"

    def _approve_tool(self, name: str, args: dict[str, Any], call_id: str) -> str | None:
        title = str(args.get("description") or args.get("command") or args.get("path") or name)[:120]
        return self._ask_permission(name, title, self._tool_kind(name), args, call_id=call_id)

    def update(self, **update: Any) -> None:
        self.write({"jsonrpc": "2.0", "method": "session/update",
                    "params": {"sessionId": self.ctl.dir.name, "update": update}})

    def text(self, kind: str, text: str) -> None:
        if text:
            self.update(sessionUpdate=kind, content={"type": "text", "text": text})

    def start_tool(self, event: dict[str, Any]) -> None:
        key = str(event.get("call_id") or "_default")
        tid = uuid.uuid4().hex
        self.tools_by_call[key] = (tid, "")
        self._last_tool_key = key
        args = event.get("args") or {}
        name = event.get("name", "tool")
        kind = self._tool_kind(name)
        extra: dict[str, Any] = {}
        if name in ("edit_file", "read_file", "grep_files", "glob_files"):
            raw_p = str(args.get("path") or ("." if name in ("grep_files", "glob_files") else "")).strip()
            if raw_p:
                raw = Path(raw_p)
                if not raw.is_absolute():
                    raw = Path(self._cfg().get("workdir") or ".") / raw
                loc: dict[str, Any] = {"path": str(raw.resolve())}
                if name == "read_file" and isinstance(args.get("start_line"), int) and args["start_line"] > 0:
                    loc["line"] = args["start_line"]
                extra["locations"] = [loc]
        self.update(sessionUpdate="tool_call", toolCallId=tid, title=str(args.get("description") or name),
                    kind=kind, status="in_progress", rawInput=args, **extra)

    def tool_update(self, text: str, status: str, diff: dict[str, Any] | None = None,
                    call_id: str | None = None) -> None:
        key = str(call_id or self._last_tool_key or "")
        pair = self.tools_by_call.get(key)
        if not pair:
            return
        tid = pair[0]
        blocks: list[dict[str, Any]] = []
        if diff and isinstance(diff.get("path"), str):
            blocks.append({"type": "diff", "path": diff["path"],
                           "oldText": diff.get("oldText"), "newText": str(diff.get("newText") or "")})
        blocks.append({"type": "content", "content": {"type": "text", "text": text}})
        self.update(sessionUpdate="tool_call_update", toolCallId=tid, status=status, content=blocks)

    def _emit_usage(self, data: dict[str, Any]) -> None:
        used = max(0, int(data.get("last_context_tokens") or 0))
        size = int(data.get("context_window") or 0)
        if size <= 0:
            return
        upd: dict[str, Any] = {"sessionUpdate": "usage_update", "used": used, "size": size}
        if data.get("cost_known"):
            upd["cost"] = {"amount": float(data.get("cost_usd") or 0.0), "currency": "USD"}
        self.update(**upd)

    def event(self, event: dict[str, Any]) -> None:
        with self.lock:
            kind = event["type"]
            if kind == "title" and event.get("title"):
                self.update(sessionUpdate="session_info_update", title=str(event["title"]))
                return
            if not self.active:
                return
            if kind in ("text", "reasoning"):
                self.text("agent_message_chunk" if kind == "text" else "agent_thought_chunk", event.get("delta", ""))
            elif kind in ("retry", "transport_fallback"):
                # ACP chunks cannot be retracted; separate a restarted response from its partial predecessor.
                self.text("agent_message_chunk", "\n\n[Retrying the model request; partial output may repeat.]\n\n")
            elif kind == "tool_start":
                self.start_tool(event)
            elif kind == "tool_output":
                key = str(event.get("call_id") or self._last_tool_key or "")
                pair = self.tools_by_call.get(key)
                if pair:
                    buf = (pair[1] + event.get("delta", ""))[:control.OUTPUT_MAX]
                    self.tools_by_call[key] = (pair[0], buf)
                    self.tool_update(buf, "in_progress", call_id=key)
            elif kind == "tool_end":
                key = str(event.get("call_id") or self._last_tool_key or "")
                self.tool_update(event.get("output", ""), "completed" if event.get("ok") else "failed",
                                 diff=event.get("diff"), call_id=key)
                self.tools_by_call.pop(key, None)
            elif kind == "usage":
                self._emit_usage(event)
            elif kind == "compaction_start":
                self.update(sessionUpdate="compaction_update", status="in_progress")
            elif kind == "compaction":
                ok = event.get("kind") != "compaction_failed"
                self.update(sessionUpdate="compaction_update", status="completed" if ok else "failed")
            elif kind == "turn_end":
                self.status = event["status"]
                if self.status not in ("replied", "interrupted", "error"):
                    self.text("agent_message_chunk", event.get("summary", ""))

    def prompt(self, rid: Any, blocks: Any, finish: Callable[[Any, dict], None]) -> None:
        text, images = content(blocks)
        with self.lock:
            if self.active:
                raise RpcError(-32000, "A prompt is already running in this session.")
            if session.credentials_problem(self.ctl.agent.cfg):
                raise RpcError(-32000, "Authentication required. Run `freehand login` in a terminal first.")
            self.active, self.cancelled, self.status = True, False, "error"
            self._perm_cancel.clear()
        try:
            self.ctl.send(text, images)
        except Exception:
            self.active = False
            raise

        def wait() -> None:
            self.ctl.worker.join()
            while True:
                self.cancel_done.wait()
                with self.lock:
                    if not self.cancel_done.is_set():
                        continue
                    for key, (_tid, buf) in list(self.tools_by_call.items()):
                        self.tool_update(buf, "failed", call_id=key)
                    self.tools_by_call.clear()
                    reasons = {"replied": "end_turn", "done": "end_turn", "stopped_refusal": "refusal",
                               "stopped_max_turns": "max_turn_requests", "context_full": "max_tokens"}
                    if self.cancelled or self.status == "interrupted":
                        reply = {"result": {"stopReason": "cancelled"}}
                    elif self.status in reasons:
                        reply = {"result": {"stopReason": reasons[self.status]}}
                    else:
                        reply = {"error": {"code": -32603,
                                           "message": "The Freehand turn failed or reached a usage limit."}}
                    self.active = False
                    finish(rid, reply)
                    return

        self.finished = threading.Thread(target=wait, name="freehand-acp-prompt", daemon=True)
        self.finished.start()

    def cancel(self) -> None:
        with self.lock:
            if not self.active:
                return
            self.cancelled = True
            self._perm_cancel.set()
            self.cancel_done.clear()
        try:
            self.ctl.interrupt()
            self.broker.cancel()
        finally:
            self.cancel_done.set()

    def replay(self) -> None:
        for event in control.history(self.ctl.dir):
            kind = event["type"]
            if kind in ("user", "assistant", "thought"):
                self.text({"user": "user_message_chunk", "assistant": "agent_message_chunk",
                           "thought": "agent_thought_chunk"}[kind], event.get("text", ""))
                for name in event.get("pictures", []):
                    data, mime = self.ctl.image_file(str(self.ctl.dir / "images" / name))
                    self.update(sessionUpdate="user_message_chunk", content={"type": "image", "mimeType": mime,
                                                                            "data": base64.b64encode(data).decode()})
            elif kind == "tool":
                self.start_tool(event)
                self.tool_update(event.get("output", ""), "completed" if event.get("ok") else "failed")
                self.tools_by_call.clear()

    def close(self) -> None:
        self.cancel()
        self.ctl.closed = True
        self.ctl.suggestions.cancel()
        if self.ctl.tail:
            self.ctl.tail.set()
        if self.finished:
            self.finished.join(10)
        self.broker.close()
        self.ctl.listeners.remove(self.event)


class Server:
    def __init__(self, write: Callable[[dict], None], overrides: dict[str, Any] | None = None):
        self.write, self.overrides = write, overrides or {}
        self.initialized = False
        self.sessions: dict[str, Conversation] = {}
        self.pending: set[Any] = set()
        self.lock = threading.Lock()
        self._client_seq = 0
        self._client_waiters: dict[str, tuple[threading.Event, dict[str, Any]]] = {}

    def request_client(self, method: str, params: dict[str, Any],
                       cancel_event: threading.Event) -> dict[str, Any] | None:
        with self.lock:
            self._client_seq += 1
            cid = f"fh-{self._client_seq}"
            ev = threading.Event()
            box: dict[str, Any] = {}
            self._client_waiters[cid] = (ev, box)
        self.write({"jsonrpc": "2.0", "id": cid, "method": method, "params": params})
        try:
            while not ev.wait(0.05):
                if cancel_event.is_set():
                    return None
            return box.get("result") if "result" in box else None
        finally:
            with self.lock:
                self._client_waiters.pop(cid, None)

    def finish(self, rid: Any, reply: dict[str, Any]) -> None:
        with self.lock:
            self.write({"jsonrpc": "2.0", "id": rid, **reply})
            self.pending.discard(rid)

    def receive(self, raw: bytes) -> None:
        try:
            msg = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self.write({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
            return
        if isinstance(msg, dict) and msg.get("jsonrpc") == "2.0" and "method" not in msg and "id" in msg:
            key = str(msg["id"])
            with self.lock:
                waiter = self._client_waiters.get(key)
            if waiter is not None:
                ev, box = waiter
                box.update(msg)
                ev.set()
                return
        if (not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str)
                or ("id" in msg and type(msg["id"]) not in (int, str, type(None)))):
            self.write({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid request"}})
            return
        method, rid = msg["method"], msg.get("id")
        notification = "id" not in msg
        if notification and method != "session/cancel":
            return
        if not notification:
            with self.lock:
                if rid in self.pending:
                    # Do not send a second response bearing the id of the still-running request.
                    self.write({"jsonrpc": "2.0", "id": None,
                                "error": {"code": -32600, "message": "Duplicate outstanding request id"}})
                    return
                self.pending.add(rid)
        try:
            params = msg.get("params", {})
            if not isinstance(params, dict):
                raise RpcError(-32602, "params must be an object.")
            result = self.dispatch(method, params, rid)
            if method == "session/prompt":
                return
            reply = {"result": result}
        except RpcError as exc:
            reply = {"error": {"code": exc.code, "message": exc.message}}
        except ValueError:
            reply = {"error": {"code": -32602, "message": "Invalid session or MCP configuration."}}
        except control.ControlError:
            reply = {"error": {"code": -32000, "message": "Session is busy or unavailable."}}
        except Exception:
            # Client MCP values and provider errors may carry secrets. Protocol diagnostics must not echo them.
            reply = {"error": {"code": -32603, "message": "Freehand could not complete the request."}}
        if not notification:
            self.finish(rid, reply)

    def dispatch(self, method: str, params: dict[str, Any], rid: Any) -> dict[str, Any]:
        if method == "initialize":
            if self.initialized:
                raise RpcError(-32600, "Already initialized.")
            if type(params.get("protocolVersion")) is not int or params["protocolVersion"] < 1:
                raise RpcError(-32602, "protocolVersion must be a positive integer.")
            if not isinstance(params.get("clientCapabilities", {}), dict):
                raise RpcError(-32602, "clientCapabilities must be an object.")
            self.initialized = True
            return {"protocolVersion": 1, "agentInfo": {"name": "freehand", "version": __version__},
                    "agentCapabilities": {"loadSession": True,
                                          "sessionCapabilities": {"list": {}},
                                          "promptCapabilities": {"image": True, "embeddedContext": True},
                                          "mcpCapabilities": {"http": True, "sse": False}}, "authMethods": []}
        if not self.initialized:
            raise RpcError(-32600, "Initialize the connection first.")
        if method == "session/list":
            raw_cwd = params.get("cwd")
            if raw_cwd is not None:
                cwd_p = Path(string(params, "cwd")).resolve()
                rows = session.for_cwd(cwd_p, interactive_only=False)
            else:
                rows = session.all_sessions()[:50]
            out = [{"sessionId": r["id"], "cwd": str(r.get("cwd") or ""),
                    **({"title": r["title"]} if r.get("title") else {})} for r in rows]
            return {"sessions": out}
        if method in ("session/new", "session/load"):
            return self.open(params, load=method == "session/load")
        if method not in ("session/prompt", "session/cancel", "session/set_model",
                          "session/set_mode", "session/set_config_option"):
            raise RpcError(-32601, "Method not found")
        sid = string(params, "sessionId")
        conv = self.sessions.get(sid)
        if conv is None:
            raise RpcError(-32602, "Unknown sessionId; create or load the session first.")
        if method == "session/cancel":
            conv.cancel()
        elif method == "session/set_model":
            conv.set_model(string(params, "modelId"))
        elif method == "session/set_mode":
            conv.set_mode(string(params, "modeId"))
        elif method == "session/set_config_option":
            cid = string(params, "configId") if "configId" in params else string(params, "id")
            val = string(params, "value")
            if cid == "model":
                conv.set_model(val)
            elif cid == "thought_level":
                conv.set_effort(val)
            elif cid == "mode":
                conv.set_mode(val)
            else:
                raise RpcError(-32602, f"Unknown config option: {cid}")
            return {"configOptions": conv.config_options()}
        else:
            conv.prompt(rid, params.get("prompt"), self.finish)
        return {}

    def open(self, params: dict[str, Any], *, load: bool) -> dict[str, Any]:
        if len(self.sessions) >= 64 and (not load or params.get("sessionId") not in self.sessions):
            raise RpcError(-32001, "Too many open sessions; start another ACP connection.")
        cwd = Path(string(params, "cwd"))
        if not cwd.is_absolute() or not cwd.is_dir():
            raise RpcError(-32602, "cwd must be an existing absolute directory.")
        cwd = cwd.resolve()
        specs = acp_mcp.validate(params.get("mcpServers"), cwd)
        if load:
            sid = string(params, "sessionId")
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", sid):
                raise RpcError(-32602, "Invalid sessionId.")
            directory = session.sessions_dir() / sid
            if directory.is_symlink() or not (directory / "config.json").is_file():
                raise RpcError(-32602, "Session not found.")
            config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            if Path(config["workdir"]).resolve() != cwd:
                raise RpcError(-32602, "cwd does not match the saved session directory.")
            old = self.sessions.get(sid)
            if old:
                if old.active:
                    raise RpcError(-32000, "Cannot load a session while a prompt is running.")
                old.close()
                del self.sessions[sid]
        else:
            directory = session.create(cwd, interactive=True, overrides=self.overrides)
        broker = acp_mcp.Broker(directory, specs)
        try:
            ctl = control.Controller(directory, cwd)
            if ctl.locked_elsewhere():
                ctl.closed = True
                raise RpcError(-32000, "Session is running in another Freehand process.")
            known = acp_mcp.servers(session.load_settings(), directory)
            names = [name for name, spec in known.items() if not spec.get("_acp_removed")]
            ctl.mcp_names = names
            ctl.agent.mcp_server_names = list(names)
            if load and not ctl.fresh:
                ctl.mcp_refresh = ("<context>\nMCP connections have been refreshed for this session. "
                                   "The current server list replaces the earlier list.\n"
                                   + (mcp.note(names, session.own_command() + " mcp") if names else "No MCP servers.")
                                   + "\n</context>")
            conv = Conversation(ctl, broker, self.write, request_client=self.request_client)
            if load:
                conv.replay()
            self.sessions[directory.name] = conv
        except Exception:
            if "ctl" in locals():
                ctl.closed = True
                ctl.suggestions.cancel()
            broker.close()
            raise
        state = {"models": conv.models_state(), "modes": conv.modes_state(), "configOptions": conv.config_options()}
        return state if load else {"sessionId": directory.name, **state}

    def close(self) -> None:
        with self.lock:
            for ev, _ in self._client_waiters.values():
                ev.set()
        for conv in self.sessions.values():
            conv.cancel()
        for conv in self.sessions.values():
            conv.close()


class Stdio:
    """Bounded output, so a client that stops reading cannot block cancellation or exhaust memory."""
    def __init__(self, maxsize: int = 4096):
        self.queue: queue.Queue[bytes] = queue.Queue(maxsize=maxsize)
        self.stopped = threading.Event()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.write, name="freehand-acp-stdout", daemon=True)
        self.thread.start()

    def send(self, msg: dict[str, Any]) -> None:
        if self.stopped.is_set():
            return
        payload = (json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8")
        deadline = time.monotonic() + 5
        while not self.stopped.is_set():
            try:
                self.queue.put(payload, timeout=0.1)
                return
            except queue.Full:
                if time.monotonic() > deadline:
                    self.stopped.set()
                    return

    def write(self) -> None:
        fd = sys.stdout.fileno()
        os.set_blocking(fd, False)
        try:
            while not self.stopped.is_set():
                try:
                    data = memoryview(self.queue.get(timeout=.1))
                except queue.Empty:
                    if self.done.is_set():
                        return
                    continue
                deadline = time.monotonic() + 5
                while data and not self.stopped.is_set():
                    if time.monotonic() > deadline:
                        self.stopped.set()
                        break
                    if select.select([], [fd], [], .1)[1]:
                        try:
                            data = data[os.write(fd, data):]
                        except BlockingIOError:
                            continue
        except OSError:
            self.stopped.set()


def run(overrides: dict[str, Any] | None = None) -> int:
    wire = Stdio()
    server = Server(wire.send, overrides)
    buffer = b""
    previous = signal.getsignal(signal.SIGTERM)

    def stop(*_: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        fd = sys.stdin.fileno()
        while not wire.stopped.is_set():
            if not select.select([fd], [], [], .1)[0]:
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            buffer += chunk
            while b"\n" in buffer:
                raw, buffer = buffer.split(b"\n", 1)
                if len(raw) > MAX_BYTES:
                    raise RpcError(-32600, "ACP message exceeds 16 MiB.")
                server.receive(raw)
            if len(buffer) > MAX_BYTES:
                raise RpcError(-32600, "ACP message exceeds 16 MiB.")
    except RpcError as exc:
        wire.send({"jsonrpc": "2.0", "id": None, "error": {"code": exc.code, "message": exc.message}})
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    finally:
        with contextlib.suppress(KeyboardInterrupt):
            server.close()
        wire.done.set()
        wire.thread.join(6)
        signal.signal(signal.SIGTERM, previous)
    return 0
