#!/usr/bin/env python3
"""Sprite32 Web Training Monitor — lightweight stdlib HTTP server for monitoring training runs.

Endpoints (all read-only):
  /                          the single-file frontend (monitor_frontend.html)
  /api/runs                  runs found in --output-dir
  /api/status/<run>          step, speed, ETA, losses, liveness, GPU
  /api/log/<run>?offset=N    training log records appended since byte offset N
  /api/benchmark/<run>       per-export benchmark numbers and the images that exist for each export
  /api/samples/<run>         preview image filenames, newest first
  /api/gpu                   nvidia-smi query (cached for a few seconds)
  /samples/<run>/<file>      a preview PNG
  /file/<run>/<relpath>      a .png/.json/.txt under the run's benchmark/, previews/ or samples/
"""

import argparse
import gzip
import json
import math
import re
import shutil
import statistics
import subprocess
import threading
import time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote

ACTIVE_S = 120  # a log record lands every ~16 s; validation/preview/checkpoint pauses stay under this
BENCH_QUIET_S = 1800  # an open benchmark block counts as running while eval.log moved this recently
FILE_TYPES = {".png": "image/png", ".json": "application/json", ".txt": "text/plain; charset=utf-8"}
FILE_ROOTS = ("benchmark", "previews", "samples")
SAFE_PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+=,\- ]*")
BENCH_IMAGES = (("text", "Text"), ("text_site", "Text (site)"), ("text_typed", "Text (typed)"),
                ("diversity", "Diversity"), ("copies", "Copies"))


def _finite(x):
    """NaN/inf -> None: browsers' JSON.parse rejects Python's NaN literal."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x


def _num(x):
    """A finite number, else None (bool is not a number here)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return x if math.isfinite(x) else None


def _sig(x, digits=6):
    x = _num(x)
    if x is None or isinstance(x, int):
        return x
    return float(f"{x:.{digits}g}")


def log_file(run_dir: Path) -> Path:
    """hf_train.py writes training_log.jsonl; older runs wrote training_log.json (both one JSON object per line)."""
    old = run_dir / "training_log.json"
    return old if old.exists() else run_dir / "training_log.jsonl"


def _has_entries(d: Path) -> bool:
    try:
        return d.is_dir() and any(d.iterdir())
    except OSError:
        return False


def samples_dir(run_dir: Path) -> Path:
    """hf_train.py: previews/ (its samples/ holds hf_sample.py grids); older runs: samples/."""
    prev = run_dir / "previews"
    return prev if _has_entries(prev) else run_dir / "samples"


def normalize(entry: dict) -> dict:
    """hf_train.py val records {"step", "val": {..., "val_mean", "train_mean"}} -> val_loss / val_train_loss."""
    val = entry.get("val")
    if isinstance(val, dict) and "val_mean" in val:
        entry = {"step": entry.get("step"), "val_loss": val["val_mean"], "val_train_loss": val.get("train_mean"),
                 "val_detail": val, "attn_logit_max": entry.get("attn_logit_max")}
    return entry


def find_runs(output_dir: Path) -> list[dict]:
    """Scan output_dir for directories that look like training runs."""
    runs = []
    if not output_dir.is_dir():
        return runs
    now = time.time()
    for entry in sorted(output_dir.iterdir()):
        try:
            if not entry.is_dir() or not SAFE_PART.fullmatch(entry.name):
                continue
            has_log = log_file(entry).exists()
            sdir = samples_dir(entry)
            has_samples = _has_entries(sdir)
            if has_log or has_samples:
                mtime = (log_file(entry) if has_log else sdir).stat().st_mtime
                runs.append({"name": entry.name, "has_log": has_log, "has_samples": has_samples,
                             "mtime": mtime, "active": has_log and now - mtime < ACTIVE_S})
        except OSError:
            continue
    return runs


def read_log(log_path: Path, offset: int = 0) -> dict:
    """Records appended since byte `offset`, in a compact form:
    {"offset": next offset, "reset": offset was not usable, "loss": [[step, loss, lr, grad_norm, steps_per_sec]],
     "val": [{"step", "val", "train", "sigmas": {"0.01": [val, train]}, "attn_max"}]}.
    A byte offset (not a step) is the cursor because a validation record carries the same step as the loss
    record written a little before it. Only complete lines are consumed."""
    out = {"offset": 0, "reset": False, "loss": [], "val": []}
    try:
        size = log_path.stat().st_size
    except OSError:
        out["reset"] = offset > 0
        return out
    if offset < 0 or offset > size:  # log was replaced by a shorter one
        offset, out["reset"] = 0, True
    with open(log_path, "rb") as f:
        if offset:  # the cursor must sit just after a newline, else it is not one of ours
            f.seek(offset - 1)
            if f.read(1) != b"\n":
                offset, out["reset"] = 0, True
        f.seek(offset)
        data = f.read(size - offset)
    end = data.rfind(b"\n") + 1
    out["offset"] = offset + end
    for line in data[:end].splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        entry = normalize(entry)
        step = _num(entry.get("step"))
        if step is None:
            continue
        if "loss" in entry:
            out["loss"].append([step, _sig(entry.get("loss")), _sig(entry.get("lr")),
                                _sig(entry.get("grad_norm"), 4), _sig(entry.get("steps_per_sec"), 4)])
        if "val_loss" in entry:
            detail = entry.get("val_detail") or {}
            sigmas = {}
            for k, v in detail.items():
                if k.startswith("val_") and k != "val_mean":
                    sigmas[k[4:]] = [_sig(v, 5), _sig(detail.get("train_" + k[4:]), 5)]
            logits = entry.get("attn_logit_max")
            attn = [v for v in logits.values() if _num(v) is not None] if isinstance(logits, dict) else []
            out["val"].append({"step": step, "val": _sig(entry.get("val_loss")),
                               "train": _sig(entry.get("val_train_loss")), "sigmas": sigmas,
                               "attn_max": _sig(max(attn), 4) if attn else None})
    return out


def list_samples(samples_dir: Path) -> list[str]:
    """List sample PNG filenames sorted newest-first."""
    try:
        files = [f.name for f in samples_dir.iterdir() if f.suffix.lower() == ".png" and SAFE_PART.fullmatch(f.name)]
    except OSError:
        return []
    files.sort(reverse=True)
    return files


# ---------------------------------------------------------------- GPU

_gpu_lock = threading.Lock()
_gpu_cache = {"t": 0.0, "data": None}
GPU_FIELDS = ("name", "utilization.gpu", "memory.used", "memory.total", "temperature.gpu", "power.draw")


def gpu_info(ttl: float = 5.0):
    """One `nvidia-smi --query-gpu` (a read-only query), cached for `ttl` seconds. None without nvidia-smi."""
    with _gpu_lock:
        if time.time() - _gpu_cache["t"] < ttl:
            return _gpu_cache["data"]
        data = None
        exe = shutil.which("nvidia-smi")
        if exe:
            try:
                res = subprocess.run([exe, "--query-gpu=" + ",".join(GPU_FIELDS), "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=4)
                gpus = []
                for line in res.stdout.strip().splitlines() if res.returncode == 0 else []:
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) != len(GPU_FIELDS):
                        continue

                    def f(s):
                        try:
                            return float(s)
                        except ValueError:
                            return None
                    gpus.append({"name": parts[0], "util": f(parts[1]), "mem_used": f(parts[2]),
                                 "mem_total": f(parts[3]), "temp": f(parts[4]), "power": f(parts[5])})
                data = gpus or None
            except (OSError, subprocess.SubprocessError):
                data = None
        _gpu_cache.update(t=time.time(), data=data)
        return data


# ---------------------------------------------------------------- benchmark

def _bench_time(tokens: list[str]):
    """['Thu', 'Nov', '26', '02:06:49', 'EST', '2026'] (`date` output) -> epoch seconds in this machine's zone."""
    try:
        return time.mktime(time.strptime(" ".join(tokens[:4] + tokens[5:6]), "%a %b %d %H:%M:%S %Y"))
    except (ValueError, IndexError, OverflowError):
        return None


def parse_results(path: Path):
    """scripts/benchmark.sh results.txt -> (metrics by export name, blocks).
    Lines: "started <date> ...", "<name> long_g3.0 Final FID: 9.90", "<name> text_exact 0.43",
    "<name>_long_g3.0  clip_score 26.65  (n=10000)", "done <date>". A block is one started..done span."""
    metrics, blocks, block = {}, [], None
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return metrics, blocks
    for line in lines:
        tok = line.split()
        if not tok:
            continue
        if tok[0] == "started" and len(tok) >= 7:
            block = {"started": _bench_time(tok[1:7]), "done": None, "names": []}
            blocks.append(block)
            continue
        if tok[0] == "done" and len(tok) >= 7:
            if block is not None:
                block["done"] = _bench_time(tok[1:7])
            block = None
            continue
        name = key = None
        m = re.fullmatch(r"(\S+) (\S+) Final FID: ([-+\d.eE]+)\s*", line)
        if m:
            name, key = m.group(1), "fid_" + m.group(2)
        else:
            m = re.fullmatch(r"(\S+)_((?:long|short)(?:_g[\d.]+)?)\s+clip_score\s+([-+\d.eE]+).*", line)
            if m:
                name, key = m.group(1), "clip_" + m.group(2)
            else:
                m = re.fullmatch(r"(\S+) ([A-Za-z_][\w.]*) ([-+\d.eE]+)\s*", line)
                if m:
                    name, key = m.group(1), m.group(2)
        if not m:
            continue
        try:
            value = float(m.group(3))
        except ValueError:
            continue
        metrics.setdefault(name, {})[key] = value
        if block is not None and name not in block["names"]:
            block["names"].append(name)
    return metrics, blocks


def _export_step(name: str):
    m = re.search(r"_(\d+)k$", name)
    return int(m.group(1)) * 1000 if m else None


def _mtime(path: Path):
    try:
        return int(path.stat().st_mtime)
    except OSError:
        return None


_bench_lock = threading.Lock()
_bench_cache = {}


def benchmark_info(run_dir: Path, ttl: float = 10.0) -> dict:
    """Per-export numbers (results.txt, plus extra_<name>/summary.json) and the images present for each export."""
    key = str(run_dir)
    with _bench_lock:
        hit = _bench_cache.get(key)
        if hit and time.time() - hit[0] < ttl:
            return hit[1]
    bench = run_dir / "benchmark"
    out = {"exports": [], "running": None, "avg_duration_s": None}
    if bench.is_dir():
        metrics, blocks = parse_results(bench / "results.txt")
        names = set(metrics)
        try:
            for p in bench.iterdir():
                m = re.fullmatch(r"grid_(.+?)\.png", p.name)
                if m and not m.group(1).endswith(".rgba"):
                    names.add(m.group(1))
                elif p.name.startswith("extra_") and p.is_dir() and (p / "summary.json").is_file():
                    names.add(p.name[len("extra_"):])
        except OSError:
            pass
        names = {n for n in names if SAFE_PART.fullmatch(n)}
        durations = [b["done"] - b["started"] for b in blocks
                     if b["started"] and b["done"] and b["names"] and 0 < b["done"] - b["started"] < 6 * 3600]
        if durations:
            out["avg_duration_s"] = statistics.median(durations)
        for name in names:
            exp = {"name": name, "step": _export_step(name), "metrics": metrics.get(name, {}), "summary": None,
                   "images": [], "prompts": None, "started": None, "done": None}
            for b in blocks:
                if name in b["names"]:
                    exp["started"], exp["done"] = b["started"], b["done"]
            grid = bench / f"grid_{name}.png"
            if grid.is_file():
                exp["images"].append({"kind": "grid", "title": "Prompt grid", "path": f"benchmark/{grid.name}",
                                      "v": _mtime(grid)})
                if (bench / f"grid_{name}.prompts.txt").is_file():
                    exp["prompts"] = f"benchmark/grid_{name}.prompts.txt"
            extra = bench / f"extra_{name}"
            for kind, title in BENCH_IMAGES:
                img = extra / f"{kind}.png"
                if img.is_file():
                    exp["images"].append({"kind": kind, "title": title, "path": f"benchmark/extra_{name}/{kind}.png",
                                          "v": _mtime(img)})
            try:
                summary = json.loads((extra / "summary.json").read_text())
                if isinstance(summary, dict):
                    exp["summary"] = {k: v for k, v in summary.items()
                                      if _num(v) is not None or (isinstance(v, str) and len(v) < 200)}
            except (OSError, ValueError):
                pass
            out["exports"].append(exp)
        out["exports"].sort(key=lambda e: (e["step"] is None, e["step"] or 0, e["name"]))
        if blocks and blocks[-1]["started"] and not blocks[-1]["done"]:
            age = time.time() - (_mtime(bench / "eval.log") or _mtime(bench / "results.txt") or 0)
            if age < BENCH_QUIET_S:
                out["running"] = {"started": blocks[-1]["started"], "names": blocks[-1]["names"],
                                  "elapsed_s": max(0.0, time.time() - blocks[-1]["started"])}
        out["_blocks"] = blocks
    with _bench_lock:
        _bench_cache[key] = (time.time(), out)
    return out


# ---------------------------------------------------------------- status

def _tail_entries(log_path: Path, nbytes: int = 131072) -> list[dict]:
    """Parsed records from the end of the log, oldest first (a validation record is ~5 KB every 100 lines)."""
    try:
        with open(log_path, "rb") as f:
            f.seek(0, 2)
            pos = f.tell()
            start = max(0, pos - nbytes)
            f.seek(start)
            chunk = f.read(pos - start)
    except OSError:
        return []
    lines = chunk.split(b"\n")
    if start:
        lines = lines[1:]  # first line is cut
    entries = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict):
            entries.append(normalize(entry))
    return entries


def _run_config(run_dir: Path) -> dict:
    try:
        cfg = json.loads((run_dir / "run_config.json").read_text())
        return cfg if isinstance(cfg, dict) else {}
    except (OSError, ValueError):
        return {}


def _yaml_total_steps(run_dir: Path):
    """Older runs: a configs/*.yaml whose output_dir is this run (needs PyYAML; skipped without it)."""
    configs_dir = run_dir.parent.parent / "configs"
    if not configs_dir.is_dir():
        return None
    try:
        import yaml
        for cfg_file in configs_dir.glob("*.yaml"):
            with open(cfg_file) as f:
                cfg = yaml.safe_load(f) or {}
            if Path(str(cfg.get("output_dir", ""))).name == run_dir.name:
                return _num(cfg.get("num_steps"))
    except Exception:
        pass
    return None


def run_status(run_dir: Path) -> dict:
    """At-a-glance state of a run. `state`: training | benchmarking | finished | stopped | empty."""
    now = time.time()
    log_path = log_file(run_dir)
    status = {
        "name": run_dir.name, "now": now, "state": "empty", "active": False, "log_age_s": None,
        "step": None, "total_steps": None, "loss": None, "loss_avg": None, "lr": None, "grad_norm": None,
        "speed": None, "train_time_s": None, "val_loss": None, "val_train_loss": None, "val_step": None,
        "fid": None, "eta_s": None, "eta_parts": None, "next_bench_step": None, "bench_running": None,
        "export_steps": [], "gpu": None,
    }
    cfg = _run_config(run_dir)
    if cfg.get("benchmark_exports") and isinstance(cfg.get("export_steps"), list):
        status["export_steps"] = sorted(s for s in cfg["export_steps"] if _num(s) is not None)
    status["total_steps"] = _num(cfg.get("num_steps")) or _yaml_total_steps(run_dir)

    try:
        mtime = log_path.stat().st_mtime
    except OSError:
        return status
    status["log_age_s"] = max(0.0, now - mtime)
    status["active"] = status["log_age_s"] < ACTIVE_S

    entries = _tail_entries(log_path)
    losses = [e for e in entries if "loss" in e and _num(e.get("step")) is not None]
    if losses:
        last = losses[-1]
        status.update(step=last.get("step"), loss=_num(last.get("loss")), lr=_num(last.get("lr")),
                      grad_norm=_num(last.get("grad_norm")), train_time_s=_num(last.get("train_time_s")))
        recent = [e for e in losses[-10:] if e["step"] <= last["step"]]  # 10 records = 1000 steps
        vals = [_num(e.get("loss")) for e in recent]
        vals = [v for v in vals if v is not None]
        status["loss_avg"] = sum(vals) / len(vals) if vals else None
        # median of the last 30 records (~8 min): single records swing by ~2 %, which moves a 20 h ETA by 20 min
        speeds = [_num(e.get("steps_per_sec")) for e in losses[-30:] if e["step"] <= last["step"]]
        speeds = [s for s in speeds if s]
        status["speed"] = statistics.median(speeds) if speeds else None
    for e in reversed(entries):
        if status["val_loss"] is None and _num(e.get("val_loss")) is not None:
            status.update(val_loss=e["val_loss"], val_train_loss=_num(e.get("val_train_loss")),
                          val_step=e.get("step"))
        if status["fid"] is None and _num(e.get("fid")) is not None:
            status["fid"] = e["fid"]
    step, total, speed = status["step"], status["total_steps"], status["speed"]

    bench = benchmark_info(run_dir)
    running = bench.get("running") if not status["active"] else None
    status["bench_running"] = running
    done = bool(step is not None and total and step >= total)
    if status["active"]:
        status["state"] = "training"
    elif running and not done:
        status["state"] = "benchmarking"
    elif done:
        status["state"] = "finished"
    else:
        status["state"] = "stopped" if step is not None else "empty"

    # ETA = remaining steps at the recent speed + benchmarks still to run + validation/preview/checkpoint pauses
    if step is not None and total and speed and not done:
        parts = {"train_s": (total - step) / speed, "bench_s": 0.0, "bench_left": 0, "bench_avg_s": None,
                 "pause_s": 0.0}
        export_steps = status["export_steps"]
        if export_steps:
            ahead = [s for s in export_steps if step < s <= total]
            status["next_bench_step"] = ahead[0] if ahead else None
            avg = bench.get("avg_duration_s")
            parts["bench_left"], parts["bench_avg_s"] = len(ahead), avg
            if avg:
                parts["bench_s"] = len(ahead) * avg
                if running:
                    parts["bench_s"] += max(0.0, avg - running["elapsed_s"])
        # pauses: wall time since run_config.json was written, minus training time and benchmarks, per step
        try:
            t0 = (run_dir / "run_config.json").stat().st_mtime
            train_time = status["train_time_s"]
            if train_time and step and not running:
                bench_wall = sum(b["done"] - b["started"] for b in bench.get("_blocks", [])
                                 if b["started"] and b["done"] and b["started"] >= t0 and b["done"] > b["started"])
                other = (mtime - t0) - train_time - bench_wall
                if 0 < other < 0.2 * (mtime - t0):
                    parts["pause_s"] = other / step * (total - step)
        except OSError:
            pass
        status["eta_parts"] = parts
        status["eta_s"] = parts["train_s"] + parts["bench_s"] + parts["pause_s"]

    status["gpu"] = gpu_info()
    return status


# ---------------------------------------------------------------- HTTP

class MonitorHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the training monitor."""

    output_dir: Path = Path("outputs")
    frontend_path: Path = Path("scripts/monitor_frontend.html")
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        # Suppress access logs — too noisy with polling
        pass

    def _send(self, status: int, ctype: str, body: bytes, cache: str = "no-store", compress: bool = False):
        headers = [("Content-Type", ctype), ("Cache-Control", cache), ("X-Content-Type-Options", "nosniff")]
        if compress and len(body) > 1024 and "gzip" in self.headers.get("Accept-Encoding", ""):
            body = gzip.compress(body, compresslevel=5)
            headers += [("Content-Encoding", "gzip"), ("Vary", "Accept-Encoding")]
        self.send_response(status)
        for k, v in headers:
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, data, status=200):
        self._send(status, "application/json", json.dumps(_finite(data), separators=(",", ":")).encode(),
                   compress=True)

    def _error(self, status: int, message: str):
        self._send(status, "text/plain; charset=utf-8", (message + "\n").encode())

    def _send_file(self, path: Path, ctype: str, cache: str):
        try:
            body = path.read_bytes()
        except OSError:
            self._error(404, "not found")
            return
        self._send(200, ctype, body, cache=cache, compress=not ctype.startswith("image/"))

    def _safe_run_path(self, run_name: str) -> Path | None:
        """Resolve run name to path with traversal protection."""
        # Block path traversal
        if not run_name or "/" in run_name or "\\" in run_name or ".." in run_name or "\0" in run_name:
            return None
        if not SAFE_PART.fullmatch(run_name):
            return None
        run_path = self.output_dir / run_name
        # Ensure it's actually inside output_dir
        try:
            run_path.resolve().relative_to(self.output_dir.resolve())
        except ValueError:
            return None
        if not run_path.is_dir():
            return None
        return run_path

    def _safe_file(self, run_path: Path, rel: str, roots=FILE_ROOTS) -> Path | None:
        """A regular .png/.json/.txt file under one of the run's `roots` directories, or None.
        Every path component must be a plain name (no leading dot, so no '..'), and the resolved path
        (symlinks followed) must still be inside the resolved run directory."""
        parts = rel.split("/")
        if len(parts) < 2 or len(parts) > 6 or parts[0] not in roots:
            return None
        if any(not SAFE_PART.fullmatch(p) for p in parts):
            return None
        if Path(parts[-1]).suffix.lower() not in FILE_TYPES:
            return None
        path = run_path.joinpath(*parts)
        try:
            resolved = path.resolve()
            resolved.relative_to(run_path.resolve())
            resolved.relative_to(self.output_dir.resolve())
        except (ValueError, OSError):
            return None
        if resolved.suffix.lower() not in FILE_TYPES or not resolved.is_file():
            return None
        return resolved

    def do_GET(self):
        try:
            self._route()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # one bad request must not take a handler thread down with a traceback page
            try:
                self._error(500, f"server error: {type(e).__name__}")
            except OSError:
                pass

    def _route(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path).rstrip("/")
        params = parse_qs(parsed.query)

        # Serve frontend
        if path == "":
            self._send_file(self.frontend_path, "text/html; charset=utf-8", "no-cache")
            return

        # API: list runs
        if path == "/api/runs":
            self._send_json(find_runs(self.output_dir))
            return

        if path == "/api/gpu":
            self._send_json(gpu_info())
            return

        for prefix, handler in (("/api/log/", self._api_log), ("/api/samples/", self._api_samples),
                                ("/api/status/", self._api_status), ("/api/benchmark/", self._api_benchmark)):
            if path.startswith(prefix):
                run_path = self._safe_run_path(path[len(prefix):])
                if not run_path:
                    self._send_json({"error": "run not found"}, 404)
                    return
                handler(run_path, params)
                return

        # Serve preview images (/samples/<run>/<file>) and benchmark files (/file/<run>/<relpath>)
        for prefix in ("/samples/", "/file/"):
            if path.startswith(prefix):
                run_name, _, rel = path[len(prefix):].partition("/")
                run_path = self._safe_run_path(run_name)
                if not run_path or not rel:
                    self._error(404, "not found")
                    return
                if prefix == "/samples/":
                    if "/" in rel or not rel.lower().endswith(".png"):
                        self._error(404, "not found")
                        return
                    sdir = samples_dir(run_path)
                    target = self._safe_file(run_path, f"{sdir.name}/{rel}", roots=(sdir.name,))
                else:
                    target = self._safe_file(run_path, rel)
                if not target:
                    self._error(404, "not found")
                    return
                ctype = FILE_TYPES[target.suffix.lower()]
                # images carry a ?v=<mtime> from the API listings, so they can be cached
                self._send_file(target, ctype, "public, max-age=3600" if ctype == "image/png" else "no-cache")
                return

        self._error(404, "not found")

    def _api_log(self, run_path: Path, params: dict):
        try:
            offset = int(params.get("offset", ["0"])[0])
        except ValueError:
            self._send_json({"error": "bad offset"}, 400)
            return
        self._send_json(read_log(log_file(run_path), offset))

    def _api_samples(self, run_path: Path, params: dict):
        self._send_json(list_samples(samples_dir(run_path)))

    def _api_status(self, run_path: Path, params: dict):
        self._send_json(run_status(run_path))

    def _api_benchmark(self, run_path: Path, params: dict):
        info = benchmark_info(run_path)
        self._send_json({k: v for k, v in info.items() if not k.startswith("_")})

    def do_HEAD(self):
        """Handle HEAD requests (headers only)."""
        self.do_GET()


def main():
    parser = argparse.ArgumentParser(description="Sprite32 Web Training Monitor")
    parser.add_argument("--output-dir", default="outputs", help="Training outputs directory")
    parser.add_argument("--port", type=int, default=8070, help="Server port")
    parser.add_argument("--host", default="0.0.0.0", help="Server host")
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    frontend_path = Path(__file__).parent / "monitor_frontend.html"

    if not output_dir.is_dir():
        print(f"Warning: output directory '{output_dir}' does not exist")

    MonitorHandler.output_dir = output_dir
    MonitorHandler.frontend_path = frontend_path.resolve()

    server = ThreadingHTTPServer((args.host, args.port), MonitorHandler)  # Safari opens parallel keep-alive sockets
    server.daemon_threads = True
    print(f"Sprite32 Monitor — http://{args.host}:{args.port}")
    print(f"Serving runs from: {output_dir}")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
