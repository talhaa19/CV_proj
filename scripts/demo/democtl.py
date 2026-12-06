"""Checks, starts and stops the portable OncoScope 3D demo.

    python scripts/demo/democtl.py verify [--full]
    python scripts/demo/democtl.py start [--port 8765] [--no-browser]
    python scripts/demo/democtl.py stop
    python scripts/demo/democtl.py status

SETUP.bat, START_DEMO.bat and STOP_DEMO.bat call this with the bundle's own
Python. Every path comes from this file's location, so the bundle runs from
wherever it is extracted. The demo keeps its database and uploads in
demo_data/ next to this bundle and never opens another OncoScope database.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEMO_DATA = ROOT / "demo_data"
DB_PATH = DEMO_DATA / "oncoscope_demo.db"
STORAGE_ROOT = DEMO_DATA / "storage"
LOG_DIR = DEMO_DATA / "logs"
SERVER_RECORD = DEMO_DATA / "server.json"
BUNDLE_SPEC = ROOT / "configs" / "demo_bundle.json"
EXPERIMENTS = ROOT / "configs" / "demo_research_experiments.json"
FILE_MANIFEST = ROOT / "bundle_manifest.json"  # written by scripts/build_portable_demo.py
FRONTEND_DIST = ROOT / "frontend" / "dist"
APP = "oncoscope.api.main:app"
HOST = "127.0.0.1"
DEFAULT_PORT = 8765
# Stored files sit up to 106 characters below the storage root (see
# docs/handoff/08_DEPLOYMENT_AND_REPRODUCIBILITY.md) and Windows refuses paths
# over 260 characters unless long paths are enabled.
STORAGE_ROOT_MAX_CHARS = 150

# Limits for a server anyone on the network (or a Funnel URL) can reach; see
# oncoscope/api/limits.py. A value already set in the environment wins.
PUBLIC_LIMITS = {
    "ONCOSCOPE_MAX_UPLOAD_BYTES": str(100 * 1024 * 1024),
    "ONCOSCOPE_MAX_STORAGE_BYTES": str(2 * 1024 ** 3),
    # elements per NIfTI file, channels included: a combined 4D BraTS file is
    # 240x240x155x4 = 35.7 million; 64 million is 256 MB once read as float32
    "ONCOSCOPE_MAX_VOXELS": str(64_000_000),
    "ONCOSCOPE_MAX_CONCURRENT_INFERENCE": "1",
    "ONCOSCOPE_MAX_PENDING_JOBS": "4",
    "ONCOSCOPE_RATE_LIMIT_PER_MINUTE": "600",
    "ONCOSCOPE_WRITE_RATE_LIMIT_PER_MINUTE": "60",
    "ONCOSCOPE_TRUST_LOOPBACK_PROXY": "1",
}
RUNTIME_MODULES = ("torch", "monai", "numpy", "scipy", "nibabel", "skimage", "matplotlib",
                   "fastapi", "uvicorn", "python_multipart", "sqlalchemy", "psutil")
# A quoted absolute URL ending in /api/v1 inside the built JavaScript.
REMOTE_API_BASE = re.compile(r"""["'`](https?://[^"'`\s]+?/api/v1)/?["'`]""")


def say(message: str = "") -> None:
    print(message, flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ------------------------------------------------------------------ verify ---

def verify(full: bool = False) -> list[str]:
    """Returns the problems found; an empty list means ready to start."""
    problems: list[str] = []
    if sys.version_info[:2] != (3, 12) or sys.maxsize <= 2 ** 32:
        problems.append(f"Python 3.12 (64-bit) is required, this is {sys.version.split()[0]} ({64 if sys.maxsize > 2 ** 32 else 32}-bit)")
    if not Path(sys.prefix).resolve().is_relative_to(ROOT):
        problems.append(f"not running in this bundle's environment ({sys.prefix}); use SETUP.bat, then START_DEMO.bat")

    for module in RUNTIME_MODULES:
        try:
            __import__(module)
        except Exception as e:  # noqa: BLE001 -- a DLL load failure is an OSError, not an ImportError
            hint = " -- install the Microsoft Visual C++ 2015-2022 x64 runtime (see INSTALL.md)" if module == "torch" and isinstance(e, OSError) else ""
            problems.append(f"cannot import {module}: {e}{hint}")

    spec = json.loads(BUNDLE_SPEC.read_text(encoding="utf-8"))
    for relative, expected in spec["checkpoints"].items():
        path = ROOT / relative
        if not path.is_file():
            problems.append(f"missing checkpoint {relative}")
        elif sha256(path) != expected:
            problems.append(f"checkpoint {relative} does not match its recorded SHA-256 (corrupted or replaced)")
    for relative in spec["required_files"]:
        if not (ROOT / relative).is_file():
            problems.append(f"missing {relative}")
    problems += _frontend_problems()

    if len(str(STORAGE_ROOT)) > STORAGE_ROOT_MAX_CHARS:
        problems.append(f"this folder's path is too long for Windows file names ({len(str(STORAGE_ROOT))} characters to "
                        f"demo_data\\storage, limit {STORAGE_ROOT_MAX_CHARS}); move the folder somewhere shorter, e.g. C:\\OncoScope3D_Demo")

    if full:
        if not FILE_MANIFEST.is_file():
            say("note: no bundle_manifest.json (a source checkout, not a built bundle): file-by-file check skipped")
        else:
            for relative, expected in json.loads(FILE_MANIFEST.read_text(encoding="utf-8"))["sha256"].items():
                path = ROOT / relative
                if not path.is_file():
                    problems.append(f"missing {relative}")
                elif sha256(path) != expected:
                    problems.append(f"{relative} differs from the bundle as built")
    return problems


def _frontend_problems() -> list[str]:
    """The build must call its own origin ("/api/v1"). A build made with
    VITE_API_BASE pointing at a remote host would need the internet."""
    if not (FRONTEND_DIST / "index.html").is_file():
        return ["missing frontend/dist/index.html (the production frontend build)"]
    remote = set()
    for script in (FRONTEND_DIST / "assets").glob("*.js"):
        remote.update(REMOTE_API_BASE.findall(script.read_text(encoding="utf-8", errors="replace")))
    return [f"the frontend build calls a remote API ({', '.join(sorted(remote))}); rebuild it with VITE_API_BASE unset"] if remote else []


# ------------------------------------------------------- server processes ---

def _is_this_server(process, port: int) -> bool:
    """True only for a process running this bundle's backend on this port:
    the uvicorn command line START_DEMO uses, with this folder as --app-dir.
    Matches both the venv's python.exe launcher and the interpreter it
    starts; nothing else is ever stopped."""
    import psutil

    try:
        command = process.cmdline()
    except psutil.Error:
        return False
    try:
        app_dir = command[command.index("--app-dir") + 1]
        port_arg = command[command.index("--port") + 1]
    except (ValueError, IndexError):
        return False
    return APP in command and port_arg == str(port) and os.path.normcase(os.path.abspath(app_dir)) == os.path.normcase(str(ROOT))


def _record() -> dict | None:
    try:
        return json.loads(SERVER_RECORD.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _server_processes(port: int) -> list:
    """This bundle's backend processes: the one START_DEMO recorded, if it
    is still this server, and any process listening on the port that is."""
    import psutil

    found = {}
    record = _record()
    if record and record.get("port") == port:
        try:
            process = psutil.Process(record["pid"])
            if _is_this_server(process, port):
                found[process.pid] = process
        except psutil.Error:
            pass
    try:
        connections = psutil.net_connections(kind="tcp")
    except psutil.Error:
        connections = []
    for connection in connections:
        if connection.status == psutil.CONN_LISTEN and connection.laddr and connection.laddr.port == port and connection.pid:
            try:
                process = psutil.Process(connection.pid)
                if _is_this_server(process, port):
                    found[process.pid] = process
            except psutil.Error:
                pass
    return list(found.values())


def _port_answers(port: int) -> bool:
    try:
        with socket.create_connection((HOST, port), timeout=0.5):
            return True
    except OSError:
        return False


def _get(url: str, timeout: float = 5.0) -> tuple[int, bytes, str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status, response.read(), response.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers.get("Content-Type", "")


def _post_json(url: str, body: dict) -> dict:
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


# ------------------------------------------------------------------- start ---

def server_environment(port: int) -> dict:
    env = dict(os.environ)
    # The demo database and storage, always; never an operator's other database.
    env["ONCOSCOPE_DB_PATH"] = str(DB_PATH)
    env["ONCOSCOPE_STORAGE_ROOT"] = str(STORAGE_ROOT)
    env["ONCOSCOPE_FRONTEND_DIST"] = str(FRONTEND_DIST)
    # The frontend is anonymous and served from this origin: no API key, no CORS list.
    env.pop("ONCOSCOPE_API_KEY", None)
    env.pop("ONCOSCOPE_CORS_ORIGINS", None)
    for name, value in PUBLIC_LIMITS.items():
        env.setdefault(name, value)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def initialise_database(env: dict) -> None:
    """Creates the demo database's tables if they do not exist yet. Refuses
    any database outside demo_data/, so the demo cannot touch a real one."""
    db_file = Path(env["ONCOSCOPE_DB_PATH"]).resolve()
    if not db_file.is_relative_to(DEMO_DATA.resolve()):
        raise SystemExit(f"refusing to use {db_file}: the demo database must be inside {DEMO_DATA}")
    for name in ("ONCOSCOPE_DB_PATH", "ONCOSCOPE_STORAGE_ROOT"):
        os.environ[name] = env[name]
    sys.path.insert(0, str(ROOT))
    from oncoscope.storage import db as dbmod

    dbmod.init_db()


def register_experiments(base: str) -> list[str]:
    """Registers the genuine research results listed in
    configs/demo_research_experiments.json through the API, once each:
    an experiment whose name is already registered is left alone."""
    lines = []
    status, body, _ = _get(f"{base}/api/v1/research/experiments?limit=500")
    existing = {e["name"] for e in json.loads(body)["experiments"]} if status == 200 else set()
    for entry in json.loads(EXPERIMENTS.read_text(encoding="utf-8"))["experiments"]:
        if "artifact" in entry:
            path = entry["artifact"]
            if not (ROOT / path).is_file():
                lines.append(f"skipped {path}: not in this bundle")
                continue
            artifact = json.loads((ROOT / path).read_text(encoding="utf-8"))
            name, description = artifact["experiment"], artifact["description"]
        else:
            name, description, path = entry["name"], entry["description"], entry["results_json_path"]
            if not (ROOT / path).is_file():
                lines.append(f"skipped {path}: not in this bundle")
                continue
        if name in existing:
            lines.append(f"already registered: {name}")
            continue
        _post_json(f"{base}/api/v1/research/experiments", {"name": name, "description": description, "results_json_path": path})
        lines.append(f"registered: {name}")
    return lines


def start(port: int, open_browser: bool) -> int:
    url = f"http://{HOST}:{port}/"
    say("OncoScope 3D portable demo")
    say(f"  folder: {ROOT}")
    problems = verify()
    if problems:
        say("Cannot start:")
        for problem in problems:
            say(f"  - {problem}")
        return 1
    say("  checks passed: Python, packages, AdaMM checkpoints (SHA-256), frontend build, research files")

    if _server_processes(port):
        say(f"  already running at {url}")
        if open_browser:
            webbrowser.open(url)
        return 0
    if _port_answers(port):
        say(f"Port {port} is used by another program. Start on another port, for example:")
        say(f"  START_DEMO.bat --port {port + 1}")
        return 1

    for directory in (DEMO_DATA, STORAGE_ROOT, LOG_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    env = server_environment(port)
    initialise_database(env)
    say(f"  database: {DB_PATH} (demo only; contains no private studies)")

    log_path = LOG_DIR / f"server-{datetime.now().strftime('%Y%m%d-%H%M%S')}.log"
    command = [sys.executable, "-m", "uvicorn", APP, "--app-dir", str(ROOT), "--host", HOST, "--port", str(port)]
    # No console window, and not tied to this console: closing the START_DEMO
    # window leaves the backend running until STOP_DEMO.bat.
    detach = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
              if os.name == "nt" else {"start_new_session": True})
    with open(log_path, "ab") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, **detach)
    SERVER_RECORD.write_text(json.dumps({
        "pid": process.pid, "port": port, "url": url, "log": str(log_path),
        "started_at": datetime.now(timezone.utc).isoformat(), "command": command,
    }, indent=2), encoding="utf-8")
    say(f"  backend starting (process {process.pid}), log: {log_path}")

    base = url.rstrip("/")
    deadline = time.monotonic() + 240
    while True:
        if process.poll() is not None:
            say(f"The backend stopped during start-up (exit code {process.returncode}). Last lines of {log_path}:")
            say("\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]))
            return 1
        try:
            if _get(f"{base}/api/v1/system/health", timeout=2)[0] == 200:
                break
        except OSError:
            pass
        if time.monotonic() > deadline:
            say(f"The backend did not answer within 4 minutes; see {log_path}")
            return 1
        time.sleep(1)

    status, body, _ = _get(f"{base}/api/v1/system/ready", timeout=120)
    ready = json.loads(body) if status == 200 else {}
    if not ready.get("checks", {}).get("adamm_model"):
        say(f"The backend is up but reports the AdaMM model unavailable: {ready}")
        return 1
    say("  health: ok; AdaMM model loaded and architecture-verified")
    for line in register_experiments(base):
        say(f"  research results {line}")
    status, _, content_type = _get(url)
    if status != 200 or not content_type.startswith("text/html"):
        say(f"The backend does not serve the frontend at {url} (HTTP {status}, {content_type})")
        return 1

    say("")
    say(f"Ready: {url}")
    say("Sample MRI to upload: demo_samples\\ (see demo_samples\\README.md)")
    say("Stop the demo with STOP_DEMO.bat")
    if open_browser:
        webbrowser.open(url)
    return 0


# -------------------------------------------------------------------- stop ---

def stop(port: int) -> int:
    import psutil

    record = _record()
    if record and isinstance(record.get("port"), int):
        port = record["port"]
    processes = _server_processes(port)
    if not processes:
        say(f"The demo backend is not running (port {port}).")
        SERVER_RECORD.unlink(missing_ok=True)
        return 0
    # The venv's python.exe starts the real interpreter as its child. Children
    # of a verified server process are this server too; they are stopped
    # first so none is left running without its launcher.
    children = {}
    for process in processes:
        try:
            children.update({child.pid: child for child in process.children(recursive=True)})
        except psutil.Error:
            pass
    roots = [p for p in processes if p.pid not in children]
    for process in list(children.values()) + roots:
        try:
            say(f"  stopping process {process.pid} ({process.name()})")
            process.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(list(children.values()) + roots, timeout=15)
    deadline = time.monotonic() + 15
    while _port_answers(port) and time.monotonic() < deadline:
        time.sleep(0.5)
    if _port_answers(port):
        say(f"Port {port} still answers; something else may be using it.")
        return 1
    SERVER_RECORD.unlink(missing_ok=True)
    say("The demo backend is stopped.")
    return 0


def status(port: int) -> int:
    record = _record()
    if record and isinstance(record.get("port"), int):
        port = record["port"]
    processes = _server_processes(port)
    if not processes:
        say(f"Not running (port {port}).")
        return 1
    say(f"Running at http://{HOST}:{port}/ (processes {', '.join(str(p.pid) for p in processes)})")
    if record:
        say(f"Log: {record.get('log')}")
    return 0


def main() -> int:
    # A folder name outside the console's code page must not crash a message.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("verify", "start", "stop", "status"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("ONCOSCOPE_DEMO_PORT", DEFAULT_PORT)))
    parser.add_argument("--no-browser", action="store_true", help="start without opening the browser")
    parser.add_argument("--full", action="store_true", help="verify: also check every bundled file against bundle_manifest.json")
    args = parser.parse_args()
    if args.command == "verify":
        problems = verify(full=args.full)
        for problem in problems:
            say(f"PROBLEM: {problem}")
        say("Bundle verified." if not problems else f"{len(problems)} problem(s) found.")
        return 1 if problems else 0
    if args.command == "start":
        return start(args.port, open_browser=not args.no_browser)
    if args.command == "stop":
        return stop(args.port)
    return status(args.port)


if __name__ == "__main__":
    sys.exit(main())
