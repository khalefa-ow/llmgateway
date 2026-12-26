"""Run ``llmgateway serve`` in the background: a systemd user unit on Linux, a tray icon on Windows.

On Windows a per-user startup entry (HKCU Run key, no Administrator rights needed) starts one tray icon
(``llmgateway tray``) per folder at logon; the tray runs every ``llmgateway*.yaml`` profile in that folder as a
hidden ``serve`` child, restarts crashed ones, and gives start / stop / restart / log controls per profile.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

NAME = "llmgateway"
REGISTRY_KEY = r"Software\llmgateway"


def remembered_config_dir() -> Path | None:
    """Return the configuration folder saved by the Windows installer/service."""

    if os.name != "nt":
        return None
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, REGISTRY_KEY) as key:
            value, _ = winreg.QueryValueEx(key, "ConfigDir")
        path = Path(str(value)).expanduser()
        return path if path.is_dir() else None
    except (FileNotFoundError, OSError, ValueError):
        return None


def remember_config_dir(path: str | Path) -> None:
    """Persist the user's gateway folder for later tray/service commands."""

    if os.name != "nt":
        return
    import winreg

    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, REGISTRY_KEY) as key:
        winreg.SetValueEx(key, "ConfigDir", 0, winreg.REG_SZ, str(Path(path).resolve()))


def gui_python() -> str:
    """pythonw.exe next to the current interpreter on Windows (no console window), else the interpreter."""

    exe = Path(sys.executable)
    windowless = exe.with_name("pythonw.exe")
    return str(windowless) if os.name == "nt" and windowless.is_file() else str(exe)


def console_python() -> str:
    """python.exe next to the current interpreter (which may be pythonw.exe), else the interpreter.

    `serve` must be a console program, started with CREATE_NO_WINDOW: its helpers (wandb-core) then
    share that hidden console. Under pythonw they have no console to inherit and each opens a window.
    """

    exe = Path(sys.executable)
    console = exe.with_name("python.exe")
    return str(console) if os.name == "nt" and console.is_file() else str(exe)


def serve_command(port: int, host: str, config: str | None, env_file: str | None,
                  base_dir: str | Path | None = None, command: str = "serve",
                  policy_file: str | Path | None = None) -> list[str]:
    """Absolute-path command line, so the service doesn't depend on the shell's cwd or PATH.

    ``command`` is the subcommand to run (``serve`` by default) under a console interpreter.
    """

    base = Path(base_dir or Path.cwd()).resolve()

    def absolute(path: str) -> str:
        return str((base / path).resolve()) if not Path(path).is_absolute() else str(Path(path).resolve())

    # A frozen PyInstaller executable cannot interpret ``-m llmgateway.cli``.
    # Reuse the same executable for the tray and its hidden serve child.
    if getattr(sys, "frozen", False):
        cmd = [sys.executable, command]
    else:
        cmd = [console_python(), "-m", "llmgateway.cli", command]
    cmd += ["--port", str(port), "--host", host]
    if command == "search":
        return [*cmd, "--base-dir", str(base), *(["--env-file", absolute(env_file)] if env_file else [])]
    if config:
        cmd += ["--config", absolute(config)]
    if env_file:
        cmd += ["--env-file", absolute(env_file)]
    if policy_file:
        cmd += ["--policy-file", absolute(str(policy_file))]
    return cmd


def tray_command(base_dir: str | Path, env_file: str = ".env", search_port: int = 3999) -> list[str]:
    """Command line for the one tray process that runs every gateway profile in ``base_dir``."""

    base = Path(base_dir).resolve()
    env = Path(env_file)
    env = env if env.is_absolute() else base / env
    if getattr(sys, "frozen", False):
        cmd = [sys.executable, "tray"]
    else:
        cmd = [gui_python(), "-m", "llmgateway.cli", "tray"]
    return [*cmd, "--base-dir", str(base), "--env-file", str(env.resolve()), "--search-port", str(search_port)]


def proxy_command(base_dir: str | Path, env_file: str | Path, config: str | Path,
                  port: int = 4000) -> list[str]:
    """Build the local LiteLLM proxy command managed by the tray."""

    base = Path(base_dir).resolve()
    env = Path(env_file)
    env = env if env.is_absolute() else base / env
    cfg = Path(config)
    cfg = cfg if cfg.is_absolute() else base / cfg
    if getattr(sys, "frozen", False):
        cmd = [sys.executable, "proxy"]
    else:
        cmd = [console_python(), "-m", "llmgateway.cli", "proxy"]
    return [*cmd, "--host", "127.0.0.1", "--port", str(port),
            "--config", str(cfg), "--env-file", str(env.resolve())]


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


def _pid_alive(pid: int) -> bool:
    """True when ``pid`` is a running llmgateway tray (python, or the frozen llmgateway.exe)."""

    listing = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True).stdout.lower()
    return "python" in listing or "llmgateway" in listing


def _tray_pid(workdir: Path) -> int | None:
    """PID of the running tray started for ``workdir``, or None (stale files are ignored)."""

    try:
        pid = int(pid_path(workdir).read_text().strip())
    except (OSError, ValueError):
        return None
    return pid if _pid_alive(pid) else None


def run_value_name(workdir: Path) -> str:
    """The startup entry's name: one per base folder."""

    return f"{NAME} ({workdir.resolve().name or workdir.resolve()})"


def _legacy_cleanup(workdir: Path) -> None:
    """Remove what older versions installed: one tray and startup entry per port (``llmgateway-4001``)."""

    import re
    import winreg

    for pid_file in (workdir / ".llmgateway").glob("tray-*.pid"):
        try:
            pid = int(pid_file.read_text().strip())
            if _pid_alive(pid):
                _run(["taskkill", "/PID", str(pid), "/T", "/F"])
        except (OSError, ValueError):
            pass
        pid_file.unlink(missing_ok=True)
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0,
                            winreg.KEY_QUERY_VALUE | winreg.KEY_SET_VALUE) as key:
            names, i = [], 0
            while True:
                try:
                    names.append(winreg.EnumValue(key, i)[0])
                except OSError:
                    break
                i += 1
            for name in names:
                if re.fullmatch(rf"{NAME}-\d+", name):
                    value = winreg.QueryValueEx(key, name)[0]
                    if str(workdir.resolve()).lower() in str(value).lower():
                        winreg.DeleteValue(key, name)
                        print(f"removed old per-port startup entry {name}")
    except FileNotFoundError:
        pass


def _windows(action: str, cmd: list[str], workdir: Path) -> int:
    """HKCU Run entry + one tray process for the folder: needs no Administrator rights."""

    import winreg
    name = run_value_name(workdir)

    def start() -> int:
        if _tray_pid(workdir):
            print("tray already running")
            return 0
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
        subprocess.Popen(cmd, cwd=workdir, creationflags=flags, close_fds=True, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("tray started; the gateways come up in a few seconds")
        return 0

    def stop() -> int:
        pid = _tray_pid(workdir)
        if not pid:
            print("tray not running")
            return 0
        code = _run(["taskkill", "/PID", str(pid), "/T", "/F"])  # its `serve` children exit with it
        pid_path(workdir).unlink(missing_ok=True)
        return code

    if action == "install":
        _legacy_cleanup(workdir)
        remember_config_dir(workdir)
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
            winreg.SetValueEx(key, name, 0, winreg.REG_SZ, windows_command_line(cmd))
        print(f"starts at logon: HKCU\\{RUN_KEY}\\{name}")
        stop()
        return start()
    if action == "uninstall":
        stop()
        _legacy_cleanup(workdir)
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
                winreg.DeleteValue(key, name)
        except FileNotFoundError:
            pass
        return 0
    if action == "start":
        return start()
    if action == "stop":
        return stop()
    try:  # status
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
            entry = winreg.QueryValueEx(key, name)[0]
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
