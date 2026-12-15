"""Small local diagnostics for M3 commands; no query or passage logging."""
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import subprocess
import sys
from threading import Event, Thread


class ResourceProbe:
    def __enter__(self):
        import psutil

        self.process = psutil.Process()
        self.stop = Event()
        self.start_rss = self.peak_rss = self.process.memory_info().rss

        def sample():
            while not self.stop.wait(0.05):
                self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)

        self.thread = Thread(target=sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(timeout=1)
        self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)

    @property
    def result(self):
        return {"start_rss_bytes": self.start_rss, "sampled_peak_rss_bytes": self.peak_rss,
                "scope": "current process, 50ms sampling; not exact OS peak or VRAM"}


def run_directory(root, label):
    out = Path(root) / f"{label}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    out.mkdir(parents=True, exist_ok=False)
    return out


def environment(root):
    import psutil

    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    dirty = git("status", "--porcelain")
    return {"python": sys.version, "platform": platform.platform(), "logical_cpus": os.cpu_count(),
            "ram_total_bytes": psutil.virtual_memory().total, "device": "cpu",
            "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(dirty) if dirty is not None else None}
