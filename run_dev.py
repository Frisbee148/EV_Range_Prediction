"""
Root launcher to start both FastAPI Backend and Next.js Frontend concurrently.
Usage:
    python run_dev.py
"""

import os
import sys
import subprocess
import signal
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT_DIR / "frontend"

def main():
    print("=" * 60)
    print("🚀 Starting EV Range Prediction Application")
    print(f"Backend  : http://localhost:8000 (API & Docs at /docs)")
    print(f"Frontend : http://localhost:3000")
    print("=" * 60)

    is_windows = sys.platform.startswith("win")

    # 1. Start Backend FastAPI
    backend_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "backend.app.main:app",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--reload"
    ]
    
    print("Starting Backend server...")
    backend_proc = subprocess.Popen(
        backend_cmd,
        cwd=str(ROOT_DIR),
        shell=False
    )

    # 2. Start Frontend Next.js
    npm_cmd = "npm.cmd" if is_windows else "npm"
    frontend_cmd = [npm_cmd, "run", "dev"]

    print("Starting Frontend server...")
    frontend_proc = subprocess.Popen(
        frontend_cmd,
        cwd=str(FRONTEND_DIR),
        shell=False
    )

    def shutdown(signum=None, frame=None):
        print("\n🛑 Shutting down backend and frontend...")
        for proc in (frontend_proc, backend_proc):
            if proc.poll() is None:
                proc.terminate()
        time.sleep(1)
        for proc in (frontend_proc, backend_proc):
            if proc.poll() is None:
                proc.kill()
        print("Shutdown complete.")
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    if not is_windows:
        signal.signal(signal.SIGTERM, shutdown)

    try:
        while True:
            time.sleep(0.5)
            if backend_proc.poll() is not None:
                print("❌ Backend process terminated unexpectedly.")
                shutdown()
            if frontend_proc.poll() is not None:
                print("❌ Frontend process terminated unexpectedly.")
                shutdown()
    except KeyboardInterrupt:
        shutdown()

if __name__ == "__main__":
    main()
