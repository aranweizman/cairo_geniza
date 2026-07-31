"""
gpu_history.py
--------------
Snapshot current GPU state and search for historical GPU usage evidence
across job logs in /nas/archive/haifa-data/noam/.

Run:
    python gpu_history.py
    python gpu_history.py --log_dir /nas/archive/haifa-data/noam   # scan a different root
    python gpu_history.py --days 730                                # last N days (default 730 = 2 yrs)
"""

import argparse
import glob
import os
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timedelta

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def run(cmd: str) -> str:
    """Run a shell command and return stdout (never raises)."""
    try:
        result = subprocess.run(
            cmd, shell=True, capture_output=True, text=True, timeout=30
        )
        return result.stdout.strip()
    except Exception as e:
        return f"[error: {e}]"


def section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)

# ---------------------------------------------------------------------------
# 1. Current GPU snapshot
# ---------------------------------------------------------------------------

def current_gpu_status() -> None:
    section("CURRENT GPU STATUS  (nvidia-smi)")

    # Full table
    out = run("nvidia-smi")
    print(out)

    # Per-GPU memory / utilisation in CSV
    section("PER-GPU SUMMARY")
    csv = run(
        "nvidia-smi --query-gpu=index,name,utilization.gpu,utilization.memory,"
        "memory.used,memory.free,memory.total,temperature.gpu,power.draw "
        "--format=csv,noheader,nounits"
    )
    headers = ["GPU", "Name", "GPU%", "Mem%", "MemUsed(MB)",
               "MemFree(MB)", "MemTotal(MB)", "Temp(°C)", "Power(W)"]
    print("  " + "  |  ".join(f"{h:>12}" for h in headers))
    print("  " + "-" * 110)
    for line in csv.splitlines():
        cols = [c.strip() for c in line.split(",")]
        print("  " + "  |  ".join(f"{c:>12}" for c in cols))

# ---------------------------------------------------------------------------
# 2. Accounting mode (requires nvidia-smi accounting to be enabled by admin)
# ---------------------------------------------------------------------------

def accounting_history() -> None:
    section("NVIDIA ACCOUNTING MODE  (per-process history)")

    # Check if accounting is on
    acc = run("nvidia-smi -q | grep 'Accounting Mode'")
    print(f"  Accounting Mode: {acc or 'not found'}")

    if "Enabled" not in acc:
        print(
            "\n  [!] Accounting mode is OFF — per-process GPU history is not stored.\n"
            "      An admin can enable it with:\n"
            "        sudo nvidia-smi -am 1\n"
            "      (persists until reboot; also add to /etc/rc.local for permanence)\n"
        )
        return

    # Dump accounting data
    data = run("nvidia-smi --query-accounted-apps=gpu_uuid,pid,gpu_utilization,"
               "mem_utilization,max_memory_usage,time --format=csv,noheader")
    if not data or "No accounted" in data:
        print("  No accounted processes found (buffer may have been cleared).")
    else:
        print("  PID | GPU% | Mem% | MaxMem(MB) | Time(ms)")
        for line in data.splitlines()[:50]:
            print(f"  {line}")

# ---------------------------------------------------------------------------
# 3. Scan log files for GPU activity
# ---------------------------------------------------------------------------

GPU_PATTERNS = [
    # nvidia-smi output fragments
    re.compile(r'(?i)(cuda|gpu|nvidia|vram|mig|a40|a100|v100|t4)'),
    # Our own training log pattern
    re.compile(r'(?i)(epoch|train_loss|eval_cer|step\s*\d+)'),
    # torch device lines
    re.compile(r'(?i)(device\s*[:=]\s*(cuda|mps|gpu))'),
    # Memory allocation lines
    re.compile(r'(?i)(allocated|reserved|memory).*MB'),
]

def scan_logs(log_dir: str, since_days: int) -> None:
    section(f"LOG FILE SCAN  (last {since_days} days in {log_dir})")

    cutoff = datetime.now() - timedelta(days=since_days)
    log_extensions = ('*.log', '*.out', '*.err', '*.txt', '*.sh')

    # Collect candidate files
    candidates = []
    for ext in log_extensions:
        pattern = os.path.join(log_dir, '**', ext)
        for path in glob.glob(pattern, recursive=True):
            try:
                mtime = datetime.fromtimestamp(os.path.getmtime(path))
                if mtime >= cutoff:
                    candidates.append((mtime, path))
            except OSError:
                pass

    candidates.sort(reverse=True)
    print(f"  Found {len(candidates)} log files modified after {cutoff.date()}\n")

    if not candidates:
        print("  No log files found in the given window.")
        return

    # Per-file stats
    file_stats = []
    for mtime, path in candidates:
        gpu_lines = []
        try:
            with open(path, encoding='utf-8', errors='ignore') as f:
                for lineno, line in enumerate(f, 1):
                    if any(p.search(line) for p in GPU_PATTERNS):
                        gpu_lines.append((lineno, line.rstrip()))
        except OSError:
            continue

        if gpu_lines:
            file_stats.append((mtime, path, gpu_lines))

    print(f"  {len(file_stats)} files contain GPU-related content:\n")
    for mtime, path, gpu_lines in file_stats:
        print(f"  [{mtime.strftime('%Y-%m-%d %H:%M')}]  {path}")
        print(f"    → {len(gpu_lines)} GPU-related lines")
        # Print first 3 matching lines as preview
        for lineno, text in gpu_lines[:3]:
            preview = text[:120]
            print(f"      L{lineno:5d}: {preview}")
        print()

# ---------------------------------------------------------------------------
# 4. My job history (ps / last / wtmp)
# ---------------------------------------------------------------------------

def job_history() -> None:
    section("PROCESS & LOGIN HISTORY")

    # Current processes using GPU
    print("  Currently running Python/torch processes:")
    procs = run("ps aux | grep -E '(python|torch|train)' | grep -v grep")
    if procs:
        for line in procs.splitlines():
            print(f"    {line}")
    else:
        print("    (none)")

    # Login history for the current user (last)
    print("\n  Login sessions (last 30 entries):")
    logins = run("last -n 30 noamk 2>/dev/null || last -n 30 $USER")
    for line in logins.splitlines():
        print(f"    {line}")

    # Who else is using the server now
    print("\n  Users currently on server:")
    print(run("who") or "  (none)")

# ---------------------------------------------------------------------------
# 5. Disk usage summary
# ---------------------------------------------------------------------------

def disk_usage(work_dir: str) -> None:
    section(f"DISK USAGE  ({work_dir})")
    print(run(f"df -h {work_dir}"))
    print()
    print("  Top-10 largest items in your directory:")
    top = run(f"du -sh {work_dir}/* 2>/dev/null | sort -rh | head -10")
    print(top or "  (could not read)")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--log_dir', default='/nas/archive/haifa-data/noam',
        help='Root directory to scan for log files'
    )
    parser.add_argument(
        '--days', type=int, default=730,
        help='How many days back to search (default 730 = 2 years)'
    )
    args = parser.parse_args()

    print(f"\n  GPU History Report — generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Host: {run('hostname')}")

    current_gpu_status()
    accounting_history()
    scan_logs(args.log_dir, args.days)
    job_history()
    disk_usage(args.log_dir)

    print("\n" + "="*60)
    print("  Done.")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
