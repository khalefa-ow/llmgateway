"""Run every gateway profile of a folder in the background: a tray icon on Windows, systemd user units on Linux.

On Linux ``service install`` writes one unit per ``llmswitchboard*.yaml`` (``llmswitchboard-<profile>.service``) plus
``llmswitchboard-search.service``, each set up exactly as the tray sets up its children (state folder, profile tag,
log in ``gateway-data/profiles/<name>/server.log``). They start at login, or at boot with ``loginctl enable-linger``.

On Windows a per-user startup entry (HKCU Run key, no Administrator rights needed) starts one tray icon
(``llmswitchboard tray``) per folder at logon; the tray runs every ``llmswitchboard*.yaml`` profile in that folder as a
hidden ``serve`` child, restarts crashed ones, and gives start / stop / restart / log controls per profile.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from llmswitchboard import legacy
from llmswitchboard.folders import state_folder

NAME = "llmswitchboard"
REGISTRY_KEY = r"Software\llmswitchboard"


def remembered_config_dir() -> Path | None:
    """Return the configuration folder saved by the Windows installer/service."""

    if os.name != "nt":
        return None
    import winreg

    for name in (REGISTRY_KEY, legacy.REGISTRY_KEY):
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, name) as key:
                value, _ = winreg.QueryValueEx(key, "ConfigDir")
            path = Path(str(value)).expanduser()
            if path.is_dir():
                return path
        except (OSError, ValueError):
            continue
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

    # A frozen PyInstaller executable cannot interpret ``-m llmswitchboard.cli``.
    # Reuse the same executable for the tray and its hidden serve child.
    if getattr(sys, "frozen", False):
        cmd = [sys.executable, command]
    else:
        cmd = [console_python(), "-m", "llmswitchboard.cli", command]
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
        cmd = [gui_python(), "-m", "llmswitchboard.cli", "tray"]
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
        cmd = [console_python(), "-m", "llmswitchboard.cli", "proxy"]
    return [*cmd, "--host", "127.0.0.1", "--port", str(port),
            "--config", str(cfg), "--env-file", str(env.resolve())]


def _quote(value: str) -> str:
    return '"%s"' % value.replace("\\", "\\\\").replace('"', r'\"') if any(c in value for c in ' "\\') else value


def systemd_unit(cmd: list[str], workdir: Path, env: dict[str, str] | None = None,
                 description: str = "llmswitchboard", log: Path | None = None) -> str:
    lines = [f"Environment={_quote(f'{k}={v}')}" for k, v in (env or {}).items()]
    if log is not None:  # same place as on Windows, so "where is the log" has one answer
        lines += [f"StandardOutput=append:{log}", "StandardError=inherit"]
    service = "\n".join([f"WorkingDirectory={workdir}", f"ExecStart={' '.join(_quote(c) for c in cmd)}",
                         "Environment=PYTHONUNBUFFERED=1", *lines, "Restart=on-failure", "RestartSec=5"])
    return (f"[Unit]\nDescription={description}\nAfter=network-online.target\n\n"
            f"[Service]\n{service}\n\n[Install]\nWantedBy=default.target\n")


def unit_dir() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "systemd" / "user"


def unit_path() -> Path:
    """The single-gateway unit older versions installed; replaced by one unit per profile."""
    return unit_dir() / f"{legacy.NAME}.service"


def _unit_name(profile: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_." else "-" for c in profile)
    return f"{NAME}-{safe}.service"


def linux_units(base_dir: str | Path, env_file: str | Path = ".env",
                search_port: int = 3999) -> dict[str, tuple[str, Path]]:
    """systemd user units for a folder, the Linux counterpart of the Windows tray: one per
    ``llmswitchboard*.yaml`` profile, with the same state folder, environment and log as the tray gives it,
    plus ``llmswitchboard-search`` (trace search for every profile). Maps unit name to (text, folder to create).

    Raises ValueError for an unreadable profile or two profiles on one port.
    """

    from llmswitchboard.config import load_config
    from llmswitchboard.tray import FOLDER_ENV, PROFILE_ENV, STATE_ENV, STATE_FILE, profile_files

    base = Path(base_dir).resolve()
    env_path = Path(env_file) if Path(env_file).is_absolute() else base / env_file
    state = state_folder(base)
    units: dict[str, tuple[str, Path]] = {}
    ports: dict[int, str] = {}
    for path in profile_files(base):
        try:
            server = load_config(path).get("server") or {}
            host, port = server.get("host") or "127.0.0.1", int(server.get("port") or 4001)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"{path.name}: {' '.join(str(exc).split())}") from exc
        if port in ports or (search_port and port == search_port):
            raise ValueError(f"{path.name} and {ports.get(port, 'trace search')} both use port {port}")
        ports[port] = path.name
        folder = state / "profiles" / path.stem
        env = {PROFILE_ENV: path.stem, STATE_ENV: str(state / STATE_FILE), FOLDER_ENV: str(folder)}
        cmd = serve_command(port, host, str(path), str(env_path), folder)
        units[_unit_name(path.stem)] = (systemd_unit(cmd, folder, env, f"llmswitchboard profile {path.stem} (port {port})",
                                                     folder / "server.log"), folder)
    if units and search_port:
        folder = state / "search"
        cmd = serve_command(search_port, "127.0.0.1", None, str(env_path), base, command="search")
        units[f"{NAME}-search.service"] = (systemd_unit(cmd, base, None, f"llmswitchboard trace search (port {search_port})",
                                                        folder / "search.log"), folder)
    return units


def installed_units() -> list[str]:
    folder = unit_dir()
    return sorted(p.name for name in (NAME, legacy.NAME) for p in folder.glob(f"{name}-*.service")) if folder.is_dir() else []


def manage_linux(action: str, units: dict[str, tuple[str, Path]]) -> int:
    """install / uninstall / start / stop / restart / status for every profile's unit."""

    systemctl = ["systemctl", "--user"]
    if action == "install":
        stale = [u for u in installed_units() if u not in units]
        if unit_path().is_file():  # the single unit of older versions
            stale.append(unit_path().name)
        if stale:
            _run([*systemctl, "disable", "--now", *stale])
            for name in stale:
                (unit_dir() / name).unlink(missing_ok=True)
        unit_dir().mkdir(parents=True, exist_ok=True)
        for name, (text, folder) in units.items():
            folder.mkdir(parents=True, exist_ok=True)
            (unit_dir() / name).write_text(text, encoding="utf-8")
            print(f"wrote {unit_dir() / name}")
        if _run([*systemctl, "daemon-reload"]):
            return 1
        # restart, not start: a reinstall (new build, edited profile) must pick up the new command
        return _run([*systemctl, "enable", *units]) or _run([*systemctl, "restart", *units])
    names = installed_units() + ([unit_path().name] if unit_path().is_file() else [])
    if not names:
        print("not installed (run: llmswitchboard service install --base-dir <folder>)")
        return 3 if action == "status" else 0
    if action == "uninstall":
        _run([*systemctl, "disable", "--now", *names])
        for name in names:
            (unit_dir() / name).unlink(missing_ok=True)
        return _run([*systemctl, "daemon-reload"])
    if action == "status":
        return _run([*systemctl, "status", "--no-pager", "--lines=3", *names])
    return _run([*systemctl, action, *names])


def _run(args: list[str]) -> int:
    return subprocess.run(args).returncode


RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"


def windows_command_line(cmd: list[str]) -> str:
    """The per-user startup entry: one quoted command line (no working directory; the tray gets --base-dir)."""

    return subprocess.list2cmdline(cmd)


def pid_path(workdir: Path) -> Path:
    return state_folder(workdir) / "tray.pid"


def _pid_alive(pid: int) -> bool:
    """True when ``pid`` is a running llmswitchboard tray (python, or the frozen llmswitchboard.exe)."""

    listing = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True,
                             creationflags=subprocess.CREATE_NO_WINDOW).stdout.lower()  # type: ignore[attr-defined]
    return any(name in listing for name in ("python", NAME, legacy.NAME))


def _tray_pid(workdir: Path) -> int | None:
    """PID of the running tray started for ``workdir``, or None (stale files are ignored)."""

    try:
        pid = int(pid_path(workdir).read_text().strip())
    except (OSError, ValueError):
        return None
    return pid if _pid_alive(pid) else None


def run_value_name(workdir: Path, name: str = NAME) -> str:
    """The startup entry's name: one per base folder."""

    return f"{name} ({workdir.resolve().name or workdir.resolve()})"


def _legacy_cleanup(workdir: Path) -> None:
    """Remove what older versions installed: one tray and startup entry per port (``llmgateway-4001``),
    and the folder's startup entry under the old project name."""

    import re
    import winreg

    for pid_file in state_folder(workdir).glob("tray-*.pid"):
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
                if name == run_value_name(workdir, legacy.NAME):
                    winreg.DeleteValue(key, name)
                    print(f"removed old startup entry {name}")
                elif re.fullmatch(rf"{legacy.NAME}-\d+", name):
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
    """Windows: the tray's startup entry. (Linux uses ``manage_linux``, one unit per profile.)"""

    return _windows(action, cmd, workdir)
