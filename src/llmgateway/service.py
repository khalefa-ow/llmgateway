"""Run ``llmgateway serve`` in the background: a systemd user unit on Linux, a tray icon on Windows.

On Windows a per-user startup entry (HKCU Run key, no Administrator rights needed) starts the tray icon
(``llmgateway tray``) at logon; the tray runs ``serve`` as a hidden child, restarts it if it crashes, and gives
start / stop / restart / log controls.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

NAME = "llmgateway"


def gui_python() -> str:
    """pythonw.exe next to the current interpreter on Windows (no console window), else the interpreter."""

    exe = Path(sys.executable)
    windowless = exe.with_name("pythonw.exe")
    return str(windowless) if os.name == "nt" and windowless.is_file() else str(exe)


def serve_command(port: int, host: str, config: str | None, env_file: str | None,
                  base_dir: str | Path | None = None, command: str = "serve") -> list[str]:
    """Absolute-path command line, so the service doesn't depend on the shell's cwd or PATH.

    ``command="tray"`` runs the tray icon (which starts ``serve`` itself) under a windowless interpreter.
    """

    base = Path(base_dir or Path.cwd()).resolve()

    def absolute(path: str) -> str:
        return str((base / path).resolve()) if not Path(path).is_absolute() else str(Path(path).resolve())

    python = gui_python() if command == "tray" else sys.executable
    cmd = [python, "-m", "llmgateway.cli", command, "--port", str(port), "--host", host]
    if config:
        cmd += ["--config", absolute(config)]
    if env_file:
        cmd += ["--env-file", absolute(env_file)]
    if command == "tray":
        cmd += ["--base-dir", str(base)]
    return cmd


def systemd_unit(cmd: list[str], workdir: Path) -> str:
    quoted = " ".join('"%s"' % c.replace('"', r'\"') if " " in c else c for c in cmd)
    return (f"[Unit]\nDescription=llmgateway Responses API\nAfter=network-online.target\n\n"
            f"[Service]\nWorkingDirectory={workdir}\nExecStart={quoted}\nRestart=on-failure\nRestartSec=5\n\n"
            f"[Install]\nWantedBy=default.target\n")


def unit_path() -> Path:
    return Path.home() / ".config" / "systemd" / "user" / f"{NAME}.service"


def _run(args: list[str]) -> int:
    return subprocess.run(args).returncode


RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"


def windows_command_line(cmd: list[str]) -> str:
    """The per-user startup entry: one quoted command line (no working directory; the tray gets --base-dir)."""

    return subprocess.list2cmdline(cmd)


def pid_path(workdir: Path) -> Path:
    return workdir / ".llmgateway" / "tray.pid"


def _tray_pid(workdir: Path) -> int | None:
    """PID of the running tray started from ``workdir``, or None (stale files are ignored)."""

    try:
        pid = int(pid_path(workdir).read_text().strip())
    except (OSError, ValueError):
        return None
    listing = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True).stdout.lower()
    return pid if "python" in listing else None


def _windows(action: str, cmd: list[str], workdir: Path) -> int:
    """HKCU Run entry + tray process: needs no Administrator rights, unlike Task Scheduler."""

    import winreg

    def start() -> int:
        if _tray_pid(workdir):
            print("tray already running")
            return 0
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
        subprocess.Popen(cmd, cwd=workdir, creationflags=flags, close_fds=True, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("tray started; the gateway comes up in a few seconds")
        return 0

    def stop() -> int:
        pid = _tray_pid(workdir)
        if not pid:
            print("tray not running")
            return 0
        code = _run(["taskkill", "/PID", str(pid), "/T", "/F"])  # its `serve` child exits with it
        pid_path(workdir).unlink(missing_ok=True)
        return code

    if action == "install":
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
            winreg.SetValueEx(key, NAME, 0, winreg.REG_SZ, windows_command_line(cmd))
        print(f"starts at logon: HKCU\\{RUN_KEY}\\{NAME}")
        stop()
        return start()
    if action == "uninstall":
        stop()
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
                winreg.DeleteValue(key, NAME)
        except FileNotFoundError:
            pass
        return 0
    if action == "start":
        return start()
    if action == "stop":
        return stop()
    try:  # status
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
            entry = winreg.QueryValueEx(key, NAME)[0]
    except FileNotFoundError:
        entry = None
    pid = _tray_pid(workdir)
    print(f"starts at logon: {entry or 'no (not installed)'}")
    print(f"tray:            {f'running (pid {pid})' if pid else 'not running'}")
    return 0 if pid else 3


def manage(action: str, cmd: list[str], workdir: Path) -> int:
    if os.name == "nt":
        return _windows(action, cmd, workdir)
    unit = unit_path()
    if action == "install":
        unit.parent.mkdir(parents=True, exist_ok=True)
        unit.write_text(systemd_unit(cmd, workdir), encoding="utf-8")
        return (_run(["systemctl", "--user", "daemon-reload"])
                or _run(["systemctl", "--user", "enable", "--now", NAME]))
    if action == "uninstall":
        _run(["systemctl", "--user", "disable", "--now", NAME])
        unit.unlink(missing_ok=True)
        return _run(["systemctl", "--user", "daemon-reload"])
    return _run(["systemctl", "--user", action, "--no-pager", NAME])
