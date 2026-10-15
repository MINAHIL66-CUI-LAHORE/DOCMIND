"""Start the API and the interface together:  python run.py

Ctrl+C stops both. Ports can be changed with --api-port / --ui-port.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def wait_for(url: str, seconds: float = 30) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1):
                return True
        except Exception:
            time.sleep(0.3)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Run DocMind (API + UI)")
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--ui-port", type=int, default=8501)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    # When binding to all interfaces, the UI still reaches the API over loopback.
    client_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    env = {**os.environ, "DOCMIND_API_URL": f"http://{client_host}:{args.api_port}"}
    api = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:create_app", "--factory",
         "--host", args.host, "--port", str(args.api_port)],
        cwd=ROOT, env=env,
    )
    if not wait_for(f"http://{client_host}:{args.api_port}/health"):
        print("The API didn't start; see the log above.", file=sys.stderr)
        api.terminate()
        return 1

    ui = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "frontend/app.py",
         "--server.port", str(args.ui_port), "--server.address", args.host],
        cwd=ROOT, env=env,
    )
    print(f"\n  DocMind is running\n  Interface  http://{args.host}:{args.ui_port}\n"
          f"  API docs   http://{args.host}:{args.api_port}/docs\n")
    try:
        while api.poll() is None and ui.poll() is None:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for proc in (ui, api):
            if proc.poll() is None:
                proc.terminate()
        for proc in (ui, api):
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
