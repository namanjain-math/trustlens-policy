"""Launch the two local TrustLens services and stop them together with Ctrl+C."""

import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
BROWSER = f"http://{HOST}:8501"
opener = build_opener(ProxyHandler({}))


def wait_for(child, url):
    for _ in range(150):
        if child.poll() is not None:
            raise RuntimeError("A service exited. See the error above.")
        try:
            with opener.open(url, timeout=1) as response:
                return response.read()
        except OSError:
            time.sleep(0.2)
    raise RuntimeError(f"Timed out connecting to {url}.")


def main():
    children = []

    def start(*args):
        child = subprocess.Popen([sys.executable, "-m", *args], cwd=ROOT)
        children.append(child)
        return child

    try:
        for port in (8000, 8501):
            with socket.socket() as check:
                if check.connect_ex((HOST, port)) == 0:
                    raise RuntimeError(
                        f"Port {port} is busy. Stop the previous server with Ctrl+C in its terminal, then try again."
                    )
        api = start(
            "uvicorn",
            "trustlens.api:app",
            "--host",
            HOST,
            "--port",
            "8000",
            "--log-level",
            "warning",
        )
        status = json.loads(wait_for(api, f"http://{HOST}:8000/health"))
        if status.get("version") != "0.5":
            raise RuntimeError("Expected the TrustLens API. Check which server is running.")
        ui = start(
            "streamlit",
            "run",
            str(ROOT / "trustlens" / "dashboard.py"),
            "--global.developmentMode=false",
            "--server.headless=true",
            "--browser.gatherUsageStats=false",
            "--server.address=" + HOST,
            "--browser.serverAddress=" + HOST,
            "--server.port=8501",
            "--server.maxUploadSize=10",
            "--theme.base=light",
            "--theme.primaryColor=#087565",
        )
        wait_for(ui, BROWSER + "/_stcore/health")
        print(
            f"Open {BROWSER} in your browser. Press Ctrl+C here to stop both services.", flush=True
        )
        while all(child.poll() is None for child in children):
            time.sleep(0.5)
        raise RuntimeError("A service stopped. See the messages above.")
    except KeyboardInterrupt:
        print("Stopping TrustLens.")
    except (RuntimeError, OSError) as error:
        print(error, file=sys.stderr)
        return 1
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
    return 0


if __name__ == "__main__":
    sys.exit(main())
