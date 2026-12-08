"""Private, lifetime-bound MCP connections supplied by an ACP client.

Only names and a socket address are persisted. Connection details travel over private pipes, never argv or config.
A separate process group per server lets cancellation stop HTTP requests as well as stdio server descendants.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from freehand import mcp, session

MAX_BYTES = 16 * 1024 * 1024
MARKER = ".state/acp-mcp.json"


def validate(raw: Any, cwd: Path) -> dict[str, dict[str, Any]]:
    if not isinstance(raw, list) or len(raw) > 64:
        raise ValueError("mcpServers must be a list of at most 64 servers.")
    out = {}
    global_names = mcp.servers(session.load_settings())
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("Each MCP server must be an object.")
        name = item.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", name):
            raise ValueError("MCP names must use letters, digits, underscore, dot or hyphen.")
        if name in out or name in global_names:
            raise ValueError("MCP server names must be unique and must not shadow global servers.")
        kind = item.get("type", "stdio")
        field = "headers" if kind == "http" else "env"
        pairs = item.get(field)
        if not isinstance(pairs, list):
            raise ValueError("MCP env/headers must be lists of name/value pairs.")
        values = {}
        for pair in pairs:
            if (not isinstance(pair, dict) or not isinstance(pair.get("name"), str) or not pair["name"]
                    or not isinstance(pair.get("value"), str) or pair["name"] in values
                    or "\x00" in pair["name"] + pair["value"]):
                raise ValueError("Invalid MCP env/header pair.")
            if kind == "http" and (not re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", pair["name"])
                                   or any(c in pair["value"] for c in "\r\n")):
                raise ValueError("Invalid MCP HTTP header.")
            values[pair["name"]] = pair["value"]
        if kind == "http":
            url = item.get("url")
            if not isinstance(url, str):
                raise ValueError("MCP HTTP servers require a URL.")
            try:
                parsed = urlsplit(url)
                valid = parsed.scheme in ("http", "https") and parsed.hostname and not parsed.fragment
                valid = valid and not parsed.username and not parsed.password and parsed.port != 0
            except ValueError:
                valid = False
            if not valid:
                raise ValueError("MCP URLs must use HTTP(S), without userinfo or fragments.")
            spec = {"url": url, "headers": values}
        elif kind == "stdio":
            command, args = item.get("command"), item.get("args")
            if (not isinstance(command, str) or not command or "\x00" in command
                    or not isinstance(args, list) or any(not isinstance(a, str) or "\x00" in a for a in args)
                    or any("=" in key for key in values)):
                raise ValueError("MCP stdio servers require command, args and env.")
            spec = {"command": command, "args": args, "env": values, "cwd": str(cwd)}
        else:
            raise ValueError("Only MCP stdio and Streamable HTTP are supported, not legacy SSE.")
        out[name] = {**spec, "_literal": True}
    return out


def metadata(directory: Path) -> dict[str, Any]:
    try:
        data = json.loads((directory / "session.json").read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError
        return data
    except FileNotFoundError:
        return {}


def binding(directory: Path, *, reconnect: bool = False) -> dict[str, Any] | None:
    try:
        info = metadata(directory)
        historic = info.get("acp_mcp_names", [])
        try:
            data = json.loads((directory / MARKER).read_text(encoding="utf-8"))
        except FileNotFoundError:
            if "acp_mcp_names" not in info:
                return None
            if not reconnect:
                raise ValueError
            data = {"names": [], "removed": historic, "socket": ""}
        if not isinstance(data, dict) or not isinstance(data["names"], list) or not isinstance(data["socket"], str):
            raise ValueError
        names = data["names"] + data.get("removed", []) + historic
        if any(not isinstance(n, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", n) for n in names):
            raise ValueError
        data["removed"] = sorted(set(names) - set(data["names"]))
        return data
    except (OSError, ValueError, KeyError, TypeError):
        raise mcp.McpError("The session MCP binding is unreadable; reconnect the ACP client.") from None


def servers(settings: dict[str, Any], directory: Path) -> dict[str, dict[str, Any]]:
    known = mcp.servers(settings)
    bound = binding(directory)
    if bound is not None:
        # Tombstones prevent removed client servers from silently becoming global servers on a later load.
        for name in set(bound["names"] + bound.get("removed", [])):
            known[name] = {"_acp_socket": bound["socket"], "_acp_removed": name not in bound["names"]}
    return known


class Remote:
    def __init__(self, name: str, spec: dict[str, Any], timeout: float):
        self.name, self.spec, self.timeout = name, spec, timeout

    def __enter__(self) -> Remote:
        return self

    def __exit__(self, *exc: Any) -> None:
        pass

    def request(self, method: str, **params: Any) -> Any:
        if self.spec.get("_acp_removed"):
            raise mcp.McpError("This MCP server is no longer supplied by the ACP client.")
        try:
            return mcp._sock_call(Path(self.spec["_acp_socket"]),
                                  {"name": self.name, "method": method, "timeout": self.timeout, **params},
                                  self.timeout + 2)["result"]
        except (OSError, ValueError, KeyError, mcp.McpError):
            raise mcp.McpError("Session MCP request failed or disconnected; reconnect the ACP client.") from None

    def tools(self) -> list[dict[str, Any]]:
        return self.request("tools")

    def call(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self.request("call", tool=tool, arguments=arguments)


class _Worker:
    def __init__(self, name: str, spec: dict[str, Any]):
        self.name, self.spec = name, spec
        self.guard = threading.RLock()
        self.proc: subprocess.Popen | None = None
        self.active = False
        self.replies: queue.Queue = queue.Queue(maxsize=1)

    def stop(self) -> None:
        with self.guard:
            proc, self.proc = self.proc, None
            if proc:
                # Killing the whole group also closes any browser/MCP descendants started by the server.
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                proc.stdin.close()
                proc.stdout.close()

    def request(self, msg: dict[str, Any], allowed: Callable[[], bool]) -> Any:
        try:
            with self.guard:
                if not allowed():
                    raise mcp.McpError("Session MCP request cancelled.")
                self.active = True
                if self.proc is None:
                    self.replies = queue.Queue(maxsize=1)
                    self.proc = subprocess.Popen([sys.executable, "-m", "freehand.acp_mcp"],
                                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                 stderr=subprocess.DEVNULL, start_new_session=True)
                    proc, replies = self.proc, self.replies
                    proc.stdin.write((json.dumps({"name": self.name, "spec": self.spec}) + "\n").encode())

                    def read() -> None:
                        try:
                            while line := proc.stdout.readline(MAX_BYTES + 1):
                                replies.put(line)
                        except (OSError, ValueError):
                            pass
                        finally:
                            with contextlib.suppress(queue.Full):
                                replies.put_nowait(b"")

                    threading.Thread(target=read, daemon=True).start()
                proc = self.proc
                proc.stdin.write((json.dumps(msg) + "\n").encode())
                proc.stdin.flush()
            raw = self.replies.get(timeout=max(.1, min(float(msg.get("timeout", 120)), 120)))
            result = json.loads(raw)
            if "error" in result:
                raise mcp.McpError("Session MCP request failed.")
            return result["result"]
        except Exception:
            self.stop()
            raise
        finally:
            self.active = False


class Slot:
    def __init__(self, name: str, spec: dict[str, Any], max_workers: int | None = None):
        self.name, self.spec = name, spec
        env_n = os.environ.get("FREEHAND_MCP_CONCURRENCY")
        raw_n = max_workers if max_workers is not None else (int(env_n) if env_n and env_n.isdigit() else 3)
        self.max_workers = max(1, min(8, raw_n))
        self._sem = threading.BoundedSemaphore(self.max_workers)
        self._pool_lock = threading.Lock()
        self._workers: list[_Worker] = []
        self._idle: list[_Worker] = []

    @property
    def proc(self) -> subprocess.Popen | None:
        with self._pool_lock:
            for w in self._workers:
                if w.proc is not None:
                    return w.proc
        return None

    @property
    def active(self) -> bool:
        with self._pool_lock:
            return any(w.active for w in self._workers)

    def stop(self) -> None:
        with self._pool_lock:
            workers = list(self._workers)
        for w in workers:
            w.stop()

    def request(self, msg: dict[str, Any], allowed: Callable[[], bool]) -> Any:
        while not self._sem.acquire(timeout=0.05):
            if not allowed():
                raise mcp.McpError("Session MCP request cancelled.")
        worker: _Worker | None = None
        try:
            if not allowed():
                raise mcp.McpError("Session MCP request cancelled.")
            with self._pool_lock:
                if self._idle:
                    worker = self._idle.pop()
                else:
                    worker = _Worker(self.name, self.spec)
                    self._workers.append(worker)
            return worker.request(msg, allowed)
        finally:
            if worker is not None:
                with self._pool_lock:
                    self._idle.append(worker)
            self._sem.release()


class Broker:
    def __init__(self, directory: Path, specs: dict[str, dict[str, Any]]):
        self.directory = directory
        state = directory / ".state"
        state.mkdir(exist_ok=True)
        self.lease = (state / "acp.lock").open("a")
        try:
            fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.lease.close()
            raise ValueError("This session is already connected to another ACP client.") from None
        self.closed = threading.Event()
        self.epoch = 0
        self.capacity = threading.BoundedSemaphore(32)
        self.slots = {name: Slot(name, spec) for name, spec in specs.items()}
        self.root: Path | None = None
        self.sock: socket.socket | None = None
        try:
            old = binding(directory, reconnect=True) or {}
            self.root = Path(tempfile.mkdtemp(prefix="freehand-acp-", dir="/tmp"))
            self.path = self.root / "mcp.sock"
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.sock.bind(str(self.path))
            self.sock.listen(16)
            self.sock.settimeout(.1)
            removed = sorted(set(old.get("names", []) + old.get("removed", [])) - specs.keys())
            # Keep names outside transient state too: losing the socket marker must not enable global fallback.
            info = metadata(directory)
            info["acp_mcp_names"] = sorted(set(removed) | specs.keys())
            session._atomic_write_json(directory / "session.json", info)
            session._atomic_write_json(directory / MARKER, {"socket": str(self.path), "names": list(specs),
                                                           "removed": removed})
            self.thread = threading.Thread(target=self.serve, name="freehand-acp-mcp", daemon=True)
            self.thread.start()
        except Exception:
            if self.sock:
                self.sock.close()
            if self.root:
                shutil.rmtree(self.root)
            self.lease.close()
            raise

    def serve(self) -> None:
        while not self.closed.is_set():
            try:
                conn, _ = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            if not self.capacity.acquire(blocking=False):
                conn.close()
                continue
            threading.Thread(target=self.handle, args=(conn, self.epoch), daemon=True).start()

    def handle(self, conn: socket.socket, epoch: int) -> None:
        try:
            with conn:
                conn.settimeout(5)
                try:
                    with conn.makefile("rb") as stream:
                        msg = json.loads(stream.readline(MAX_BYTES + 1))
                    if self.closed.is_set():
                        return
                    result = self.slots[msg["name"]].request(
                        msg, lambda: not self.closed.is_set() and self.epoch == epoch)
                    answer = {"result": result}
                except Exception:
                    # Servers can put authorization headers or URLs in their errors. Never echo those to the model.
                    answer = {"error": "Session MCP request failed."}
                with contextlib.suppress(OSError):
                    conn.sendall((json.dumps(answer) + "\n").encode())
        finally:
            self.capacity.release()

    def cancel(self) -> None:
        self.epoch += 1
        for slot in self.slots.values():
            if slot.active:
                slot.stop()

    def close(self) -> None:
        self.closed.set()
        self.sock.close()
        for slot in self.slots.values():
            slot.stop()
        self.thread.join(1)
        shutil.rmtree(self.root)
        self.lease.close()


def worker() -> None:
    hello = json.loads(sys.stdin.buffer.readline(MAX_BYTES + 1))
    with mcp.Client(hello["name"], hello["spec"]) as client:
        for raw in sys.stdin.buffer:
            try:
                msg = json.loads(raw)
                result = (client.tools() if msg["method"] == "tools"
                          else client.call(msg["tool"], msg["arguments"]))
                reply = {"result": result}
            except Exception:
                reply = {"error": "Session MCP request failed."}
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    try:
        worker()
    except Exception:
        sys.exit(1)
