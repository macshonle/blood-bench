"""Cross-platform run telemetry (timestamps, CPU time, peak RSS, and GPU/Metal memory).

Handles OS-specific measurement quirks explicitly:
- macOS (`darwin`): `resource.getrusage().ru_maxrss` is in **bytes**; Apple Silicon
  uses unified memory shared between CPU and Metal (`mlx.core.get_peak_memory()`).
- Linux / WSL2: `resource.getrusage().ru_maxrss` is in **KiB**; on WSL2, CUDA runs
  over the Windows paravirtualized driver (`/usr/lib/wsl/lib`), so driver-reported
  `cuda.mem_get_info()` includes Windows desktop/DWM VRAM overhead alongside PyTorch
  `memory_allocated()` / `max_memory_allocated()`.
"""

from __future__ import annotations

import json
import platform
import resource
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def is_wsl2() -> bool:
    if sys.platform != "linux":
        return False
    if "microsoft" in platform.release().lower():
        return True
    try:
        return "microsoft" in Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return False


def _maxrss_to_mib(raw_maxrss: int, *, plat: str | None = None) -> float:
    """Convert `ru_maxrss` to MiB (bytes on macOS/darwin, KiB on Linux/WSL2)."""
    p = sys.platform if plat is None else plat
    if p == "darwin":
        return round(raw_maxrss / (1024.0 * 1024.0), 2)
    return round(raw_maxrss / 1024.0, 2)


def platform_info() -> dict[str, Any]:
    wsl = is_wsl2()
    notes: list[str] = []
    if sys.platform == "darwin":
        notes.append("macOS: ru_maxrss reported in bytes (normalized to MiB); Metal shares unified memory with CPU RAM.")
    elif wsl:
        notes.append(
            "WSL2: ru_maxrss reported in KiB (normalized to MiB); CUDA mem_get_info() reflects host Windows DWM overhead."
        )
    else:
        notes.append("Linux: ru_maxrss reported in KiB (normalized to MiB).")
    return {
        "os": sys.platform,
        "machine": platform.machine(),
        "release": platform.release(),
        "python": platform.python_version(),
        "is_wsl2": wsl,
        "notes": notes,
    }


def snapshot_process_memory() -> dict[str, Any]:
    """Current process CPU time and peak RSS (suitable for `/health` on local servers)."""
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "cpu_user_s": round(ru.ru_utime, 3),
        "cpu_sys_s": round(ru.ru_stime, 3),
        "peak_rss_mib": _maxrss_to_mib(ru.ru_maxrss),
    }


def probe_server_health(base_url: str, *, timeout_s: float = 1.5) -> dict[str, Any] | None:
    """Best-effort GET `<server_root>/health` for local `blood-bench serve` telemetry."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    url = root + "/health"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode("utf-8"))
            return data if isinstance(data, dict) else None
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None


@dataclass
class RunTelemetryTracker:
    """Captures start/end timestamps, wall time, CPU deltas, peak RSS, and optional server VRAM."""

    started_at_utc: str
    _t0: float
    _self_u0: float
    _self_s0: float
    _child_u0: float
    _child_s0: float
    _server_start: dict[str, Any] | None = None

    @classmethod
    def start(cls, *, base_url: str | None = None) -> "RunTelemetryTracker":
        ru_self = resource.getrusage(resource.RUSAGE_SELF)
        ru_child = resource.getrusage(resource.RUSAGE_CHILDREN)
        srv = probe_server_health(base_url) if base_url else None
        return cls(
            started_at_utc=utc_now_iso(),
            _t0=time.perf_counter(),
            _self_u0=ru_self.ru_utime,
            _self_s0=ru_self.ru_stime,
            _child_u0=ru_child.ru_utime,
            _child_s0=ru_child.ru_stime,
            _server_start=srv,
        )

    def finish(self, *, base_url: str | None = None) -> dict[str, Any]:
        wall_ms = int((time.perf_counter() - self._t0) * 1000)
        ru_self = resource.getrusage(resource.RUSAGE_SELF)
        ru_child = resource.getrusage(resource.RUSAGE_CHILDREN)
        srv_end = probe_server_health(base_url) if base_url else None

        out: dict[str, Any] = {
            "started_at_utc": self.started_at_utc,
            "finished_at_utc": utc_now_iso(),
            "total_wall_ms": wall_ms,
            "platform": platform_info(),
            "client_cpu_user_s": round(max(0.0, ru_self.ru_utime - self._self_u0), 3),
            "client_cpu_sys_s": round(max(0.0, ru_self.ru_stime - self._self_s0), 3),
            "children_cpu_user_s": round(max(0.0, ru_child.ru_utime - self._child_u0), 3),
            "children_cpu_sys_s": round(max(0.0, ru_child.ru_stime - self._child_s0), 3),
            "client_peak_rss_mib": _maxrss_to_mib(ru_self.ru_maxrss),
            "children_peak_rss_mib": _maxrss_to_mib(ru_child.ru_maxrss),
        }
        if srv_end is not None and "memory" in srv_end:
            srv_block: dict[str, Any] = {
                "backend": srv_end.get("backend"),
                "memory_end": srv_end.get("memory"),
                "process_end": srv_end.get("process"),
            }
            if self._server_start is not None and "memory" in self._server_start:
                srv_block["memory_start"] = self._server_start.get("memory")
                p0 = self._server_start.get("process") or {}
                p1 = srv_end.get("process") or {}
                if "cpu_user_s" in p0 and "cpu_user_s" in p1:
                    srv_block["server_cpu_user_delta_s"] = round(
                        max(0.0, float(p1["cpu_user_s"]) - float(p0["cpu_user_s"])), 3
                    )
                if "cpu_sys_s" in p0 and "cpu_sys_s" in p1:
                    srv_block["server_cpu_sys_delta_s"] = round(
                        max(0.0, float(p1["cpu_sys_s"]) - float(p0["cpu_sys_s"])), 3
                    )
            out["server"] = srv_block
        return out
