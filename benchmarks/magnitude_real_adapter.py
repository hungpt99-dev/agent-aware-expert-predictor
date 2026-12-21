"""Real-Magnitude adapter: OpenAI-compatible client, log parsing, optional fs_usage.

This module is deliberately conservative: it never invents a metric. When a metric
cannot be observed (no engine, no model, no telemetry, no permissions) it returns
TBD with a reason. The runner in ``compare_real_magnitude.py`` writes those TBDs
into RESULTS_REAL.md rather than substituting simulated numbers.

Used endpoints (Magnitude's OpenAI-compatible surface):
    GET  {base_url}/models                 -> model catalog / liveness
    POST {base_url}/chat/completions       -> chat completions (streaming preferred)

Log paths (in order of preference):
    ~/.magnitude/logs/inference.log
    $MAGNITUDE_LOG
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

DEFAULT_BASE_URL = "http://127.0.0.1:10100/inference/v1"
DEFAULT_API_KEY = "local"
DEFAULT_LOG = Path("~/.magnitude/logs/inference.log").expanduser()
TBD = "TBD"


# ---------------------------------------------------------------------------
# detection
# ---------------------------------------------------------------------------


@dataclass
class Detection:
    available: bool          # CLI or API reachable
    serving: bool            # /models returned a usable catalog
    binary: Optional[str] = None
    base_url: str = DEFAULT_BASE_URL
    models: list[dict] = field(default_factory=list)
    status: Optional[str] = None
    error: Optional[str] = None

    def as_dict(self) -> dict:
        return {
            "available": self.available,
            "serving": self.serving,
            "binary": self.binary,
            "base_url": self.base_url,
            "models": self.models[:20],
            "model_count": len(self.models),
            "status": self.status,
            "error": self.error,
        }


def _http_json(url: str, api_key: Optional[str] = None, timeout: float = 3.0) -> Any:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw) if raw.strip() else {}


def detect_magnitude(
    base_url: str = DEFAULT_BASE_URL,
    api_key: str = DEFAULT_API_KEY,
    timeout: float = 3.0,
) -> Detection:
    """Check the CLI, the /models endpoint, and ``magnitude status``.

    A binary without a running service is still "installed" but not "serving";
    the runner reports TBD with the commands needed to start/pull a model.
    """
    binary = shutil.which("magnitude")
    models: list[dict] = []
    serving = False
    status: Optional[str] = None
    error: Optional[str] = None

    try:
        data = _http_json(base_url.rstrip("/") + "/models", api_key, timeout=timeout)
        if isinstance(data, dict):
            models = list(data.get("data") or data.get("models") or [])
        elif isinstance(data, list):
            models = list(data)
        serving = bool(models) or bool(data)
    except Exception as exc:  # noqa: BLE001 - report the reason, never guess
        if binary is None:
            error = (
                "Magnitude not installed: no `magnitude` on PATH and no API at "
                f"{base_url}/models ({exc})"
            )
        else:
            error = f"`magnitude` found but the API at {base_url}/models is unreachable: {exc}"

    if binary:
        try:
            proc = subprocess.run(
                [binary, "status"], capture_output=True, text=True, timeout=15
            )
            status = (proc.stdout + proc.stderr).strip() or None
        except Exception as exc:  # noqa: BLE001
            status = f"status failed: {exc}"

    available = bool(binary or serving)
    if not available and error is None:
        error = "Magnitude not installed and no API responded"
    return Detection(
        available=available,
        serving=serving,
        binary=binary,
        base_url=base_url,
        models=models[:200],
        status=status,
        error=error,
    )


def model_catalog_text(detection: Detection) -> str:
    if not detection.models:
        return "TBD — no model catalog returned (Magnitude not installed/serving)"
    lines = ["| model id | owned | context | notes |", "| :--- | :--- | :--- | :--- |"]
    for m in detection.models[:20]:
        if not isinstance(m, dict):
            lines.append(f"| {m} | | | |")
            continue
        lines.append(
            "| {id} | {owned} | {ctx} | {notes} |".format(
                id=m.get("id") or m.get("name") or "?",
                owned=m.get("owned", ""),
                ctx=m.get("context_length") or m.get("context") or "",
                notes=m.get("quantization") or m.get("quant") or "",
            )
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# OpenAI-compatible client
# ---------------------------------------------------------------------------


@dataclass
class CompletionResult:
    content: str = ""
    completion_tokens: Optional[int] = None
    prompt_tokens: Optional[int] = None
    ttft_s: Optional[float] = None
    wall_s: Optional[float] = None
    tok_s: Optional[float] = None
    token_count_source: str = "unknown"
    usage: dict = field(default_factory=dict)
    raw: Any = None
    error: Optional[str] = None

    def as_dict(self) -> dict:
        return {
            "content_chars": len(self.content),
            "completion_tokens": self.completion_tokens,
            "prompt_tokens": self.prompt_tokens,
            "ttft_s": self.ttft_s,
            "wall_s": self.wall_s,
            "tok_s": self.tok_s,
            "token_count_source": self.token_count_source,
            "usage": self.usage,
            "error": self.error,
        }


class MagnitudeClient:
    def __init__(
        self,
        model: str,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str = DEFAULT_API_KEY,
        timeout: float = 120.0,
        stream: bool = True,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.stream = stream

    def _headers(self, extra: Optional[dict] = None) -> dict:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "text/event-stream, application/json",
        }
        if extra:
            headers.update(extra)
        return headers

    def _post(self, payload: dict, timeout: Optional[float] = None):
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/chat/completions", data=data, headers=self._headers(), method="POST"
        )
        return urllib.request.urlopen(req, timeout=timeout or self.timeout)

    def chat_completion(
        self,
        messages: Sequence[dict],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stream: Optional[bool] = None,
    ) -> CompletionResult:
        stream = self.stream if stream is None else stream
        payload: dict = {
            "model": self.model,
            "messages": list(messages),
            "temperature": 0.0 if temperature is None else temperature,
            "max_tokens": int(max_tokens if max_tokens is not None else 512),
            "stream": bool(stream),
        }
        t0 = time.perf_counter()
        try:
            if stream:
                return self._stream(payload, t0)
            return self._non_stream(payload, t0)
        except Exception as exc:  # noqa: BLE001 - surface the exact failure
            return CompletionResult(error=f"{type(exc).__name__}: {exc}")

    def _non_stream(self, payload: dict, t0: float) -> CompletionResult:
        with self._post(payload) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))
        choice = (raw.get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content") or ""
        usage = raw.get("usage") or {}
        tokens = usage.get("completion_tokens")
        wall = time.perf_counter() - t0
        if tokens is None:
            # No usage: do not claim exact tokens; estimate chars/4 and label it.
            tokens = max(1, int(len(content) / 4))
            source = "estimated (chars/4; API returned no usage)"
        else:
            source = "API usage.completion_tokens"
        return CompletionResult(
            content=content,
            completion_tokens=int(tokens),
            prompt_tokens=usage.get("prompt_tokens"),
            ttft_s=None,  # non-streaming has no separate TTFT
            wall_s=wall,
            tok_s=int(tokens) / wall if wall > 0 else None,
            token_count_source=source,
            usage=usage,
            raw=raw,
        )

    def _stream(self, payload: dict, t0: float) -> CompletionResult:
        content_parts: list[str] = []
        usage: dict = {}
        ttft: Optional[float] = None
        with self._post(payload) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    obj = json.loads(chunk)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict) and obj.get("usage"):
                    usage.update(obj["usage"])
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                text = delta.get("content") or ""
                if text:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    content_parts.append(text)
        content = "".join(content_parts)
        wall = time.perf_counter() - t0
        tokens = usage.get("completion_tokens")
        if tokens is None:
            # Some streaming endpoints omit usage until the final chunk; if it
            # never arrives, estimate and label the estimate explicitly.
            tokens = max(1, int(len(content) / 4))
            source = "estimated (chars/4; stream usage not returned)"
        else:
            source = "API usage.completion_tokens"
        decode_s = max(wall - (ttft or 0.0), 1e-9) if ttft is not None else wall
        return CompletionResult(
            content=content,
            completion_tokens=int(tokens),
            prompt_tokens=usage.get("prompt_tokens"),
            ttft_s=ttft,
            wall_s=wall,
            tok_s=int(tokens) / decode_s,
            token_count_source=source,
            usage=usage,
            raw={"streamed": True, "chunks": len(content_parts)},
        )


# ---------------------------------------------------------------------------
# log parsing (explicit counters only; never infer hit rate from tok/s)
# ---------------------------------------------------------------------------


def _to_bytes(value: float, unit: str) -> float:
    u = unit.lower()
    if u in {"b", "byte", "bytes"}:
        return value
    if u in {"kb", "kib"}:
        return value * 1024
    if u in {"mb", "mib"}:
        return value * 1024**2
    if u in {"gb", "gib"}:
        return value * 1024**3
    if u in {"tb", "tib"}:
        return value * 1024**4
    return value


def parse_magnitude_log(
    log_path: Optional[os.PathLike | str] = None,
    since: Optional[float] = None,
) -> dict:
    """Parse explicit byte/hit counters from a Magnitude log.

    Returns a dict with ``available`` False and a reason when the log has no
    per-request byte counters or no explicit hit/prefetch percentage. It does
    not derive hit rate from tok/s (that would be circular).
    """
    path = Path(log_path).expanduser() if log_path else DEFAULT_LOG
    if not path.exists():
        return {
            "available": False,
            "reason": f"log not found: {path} (set MAGNITUDE_LOG or pass log_path)",
        }
    try:
        text = path.read_text(errors="replace")
    except OSError as exc:
        return {"available": False, "reason": f"cannot read {path}: {exc}"}
    lines = text.splitlines()
    if since is not None:
        # Keep lines whose leading timestamp is >= since; tolerate ISO/unix mix.
        kept = []
        for line in lines:
            m = re.match(r"^\[?(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})", line)
            if m:
                try:
                    import datetime

                    ts = datetime.datetime.fromisoformat(m.group(1)).timestamp()
                    if ts >= since:
                        kept.append(line)
                    continue
                except ValueError:
                    pass
            kept.append(line)
        lines = kept

    byte_total = 0.0
    byte_lines = 0
    hit_rates: list[float] = []
    request_markers = 0
    for line in lines:
        if re.search(r"(?i)\b(request|request_id|req_)\b", line):
            request_markers += 1
        m = re.search(
            r"(\d[\d_]*(?:\.\d+)?)\s*(KiB|MiB|GiB|KB|MB|GB|B|bytes)\b", line, re.I
        )
        if m and re.search(r"(?i)\b(bytes|byte|iob|read_bytes|disk_read|diskread|read)\b", line, re.I):
            byte_total += _to_bytes(float(m.group(1).replace("_", "")), m.group(2))
            byte_lines += 1
        m = re.search(
            r"(?i)\b(hit|prefetch|precision)\b[^\n]{0,120}?(\d+(?:\.\d+)?)\s*%", line
        )
        if m:
            hit_rates.append(float(m.group(2)))

    available = byte_lines > 0 or bool(hit_rates)
    out = {
        "available": available,
        "bytes_total": byte_total if byte_lines else None,
        "byte_lines": byte_lines,
        "hit_rate_mean": (sum(hit_rates) / len(hit_rates)) if hit_rates else None,
        "hit_rate_samples": len(hit_rates),
        "request_markers": request_markers,
        "source": str(path),
        "log_lines": len(lines),
    }
    if not available:
        out["reason"] = (
            "no explicit per-request byte counters or hit/prefetch percentages found; "
            "tok/s is not used to infer hit rate"
        )
    return out


# ---------------------------------------------------------------------------
# optional fs_usage sampling (macOS, best effort; needs root for another pid)
# ---------------------------------------------------------------------------


def sample_fs_usage(pid: int, duration: float, interval: float = 0.5) -> dict:
    """Sample disk reads for ``pid`` with fs_usage. Optional and best-effort.

    Returns available=False with a reason when fs_usage is unavailable, the
    process is not observable without root, or no diskread counters parse.
    """
    if not shutil.which("fs_usage"):
        return {"available": False, "reason": "fs_usage not found"}
    cmd = ["fs_usage", "-w", "-f", "filesys", str(pid)]
    if os.geteuid() != 0:
        cmd = ["sudo", "-n", *cmd]
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1
        )
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": f"could not start fs_usage: {exc}"}

    bytes_read = 0.0
    samples = 0
    started = time.monotonic()
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if time.monotonic() - started >= duration:
                break
            if re.search(r"(?i)\b(diskread|disk_read|read_bytes)\b", line):
                m = re.search(r"(\d[\d_]*(?:\.\d+)?)\s*(?:bytes)?\s*$", line)
                if m:
                    bytes_read += float(m.group(1).replace("_", ""))
                    samples += 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except Exception:  # noqa: BLE001
            proc.kill()

    if samples == 0:
        return {
            "available": False,
            "reason": "fs_usage produced no parseable diskread counters (root/sudo or "
            "process visibility required); this is an estimate, not a measurement",
        }
    return {
        "available": True,
        "bytes_read": bytes_read,
        "samples": samples,
        "method": "fs_usage -f filesys sampling",
        "confidence": "sampling estimate (not a per-request counter)",
    }


# ---------------------------------------------------------------------------
# model placement / telemetry helpers
# ---------------------------------------------------------------------------


def show_model(binary: str, model_id: str, timeout: float = 20.0) -> dict:
    """Run ``magnitude models show <id>`` and capture text/memory-tier info."""
    try:
        proc = subprocess.run(
            [binary, "models", "show", model_id],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": f"models show failed: {exc}"}
    text = (proc.stdout + proc.stderr).strip()
    tier = None
    m = re.search(r"(?i)(memory[ _-]?tier|tier)\s*[:=]\s*([^\n,;]+)", text)
    if m:
        tier = m.group(2).strip()
    return {
        "available": proc.returncode == 0,
        "raw": text,
        "memory_tier": tier,
        "returncode": proc.returncode,
    }


def messages_from_json(path: os.PathLike | str) -> list[dict]:
    """Load an OpenAI-style chat transcript (list of messages or {"messages": [...]})."""
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict):
        data = data.get("messages") or data.get("prompt") or []
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of messages or an object with 'messages'")
    return [m for m in data if isinstance(m, dict) and "role" in m and "content" in m]


def synthetic_chat_messages(
    num_steps: int = 500,
    tokens_per_step: int = 4,
    num_turns: Optional[int] = None,
) -> list[dict]:
    """Deterministic transcript for smoke tests only.

    The repo's synthetic trace is expert-label-only (no text tokens), so this is
    NOT a byte-for-byte replay of the AAEP trace. For a real same-trace run,
    pass an explicit transcript via --messages-json (or extend this function
    with the model's tokenizer). The default runner marks this asymmetry as a
    fairness caveat.
    """
    num_turns = num_turns or max(1, num_steps // max(1, tokens_per_step))
    messages: list[dict] = []
    for i in range(num_turns):
        messages.append(
            {
                "role": "user",
                "content": f"Step {i}: refactor the failing test, run the suite, and summarize the diff.",
            }
        )
        messages.append(
            {
                "role": "assistant",
                "content": "I'll inspect the failing test and the surrounding module, patch the "
                "logic, run the tests, and report the diff and remaining failures.",
            }
        )
    return messages


def run_magnitude_benchmark(
    client: MagnitudeClient,
    messages: Sequence[dict],
    reps: int = 3,
) -> dict:
    """Run ``reps`` completions; return median/min-max tok/s and TBD-safe fields."""
    results: list[CompletionResult] = []
    for _ in range(max(1, reps)):
        results.append(client.chat_completion(messages))
    errors = [r.error for r in results if r.error]
    ok = [r for r in results if not r.error and r.tok_s is not None]
    if not ok:
        return {
            "available": False,
            "reason": errors[0] if errors else "no successful completion",
            "reps": [r.as_dict() for r in results],
        }
    toks = [r.tok_s for r in ok]
    ttft = [r.ttft_s for r in ok if r.ttft_s is not None]
    tokens = [r.completion_tokens for r in ok if r.completion_tokens is not None]
    return {
        "available": True,
        "reps": len(results),
        "successful_reps": len(ok),
        "tok_s_median": sorted(toks)[len(toks) // 2],
        "tok_s_min": min(toks),
        "tok_s_max": max(toks),
        "ttft_s_median": sorted(ttft)[len(ttft) // 2] if ttft else None,
        "completion_tokens_median": sorted(tokens)[len(tokens) // 2] if tokens else None,
        "token_count_source": ok[0].token_count_source,
        "per_rep": [r.as_dict() for r in results],
    }