"""One system tray icon that runs every gateway profile in a folder and controls each one.

A profile is one ``llmswitchboard*.yaml`` file in the base folder. Each runs as its own hidden ``serve`` child
whose working directory is the profile's state folder, ``gateway-data/profiles/<name>/``: its files (JSONL and
SQLite traces, response cache, W&B files, the local trace-project file) land directly there, because a
configured ``gateway-data/<x>`` path means ``<that folder>/<x>`` in a profile (see ``config.state_path``), and its log
is ``server.log`` there. So profiles never share traces, cache or trace project.

Every request a profile serves is tagged ``profile=<name>``. The tray also runs ``llmswitchboard search`` on
``--search-port`` (default 3999): one trace search page for all profiles, up even when no gateway is.

Menu: open trace search; per profile start / stop / restart, trace project, log and folder; start all,
stop all, quit. The icon is green when every profile that should run answers, amber while one starts,
red when one keeps crashing (a crashed server is restarted up to MAX_RESTARTS quick times in a row).
Needs ``llmswitchboard[tray]`` (pystray + Pillow).
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

from llmswitchboard import legacy
from llmswitchboard.folders import STATE_DIR, state_folder

MAX_RESTARTS = 5
STABLE_SECONDS = 60  # a server that stayed up this long resets the failure count
MAX_RECENT = 8
STATE_FILE = "tray.json"  # in <base>/gateway-data: recent projects and per-profile settings
PROFILE_ENV = "LLMSWITCHBOARD_PROFILE"  # set on each `serve` child: its profile name, used as a trace tag
STATE_ENV = "LLMSWITCHBOARD_TRAY_STATE"  # set on each `serve` child: the shared tray.json
FOLDER_ENV = "LLMSWITCHBOARD_STATE_DIR"  # set on each `serve` child: its own folder (see config.state_path)

COLORS = {"running": (46, 160, 67), "starting": (219, 154, 4), "external": (56, 132, 244),
          "stopped": (140, 140, 140), "crashed": (207, 34, 46), "invalid": (207, 34, 46)}
LABELS = {"running": "running", "starting": "starting…", "stopped": "stopped", "invalid": "invalid config",
          "external": "port in use by another program", "crashed": "crashed, see the log"}


def alive(url: str, timeout: float = 1.0) -> bool:
    """True when something accepts connections on ``url``'s port.

    A plain TCP connect, not an HTTP request: polling every 2 s must not flood the server's access log.
    """

    import socket
    from urllib.parse import urlsplit

    parts = urlsplit(url)
    try:
        with socket.create_connection((parts.hostname, parts.port or 80), timeout=timeout):
            return True
    except OSError:
        return False


def _open_path(path: Path) -> None:
    if os.name == "nt":
        os.startfile(path)  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["open" if os.uname().sysname == "Darwin" else "xdg-open", str(path)])


def kill_tree(proc: subprocess.Popen) -> None:
    """Stop the server and everything it started (wandb-core would otherwise outlive it)."""

    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)  # type: ignore[attr-defined]
    else:
        proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()


class Gateway:
    """One ``serve`` child process plus the state the tray shows."""

    def __init__(self, cmd: list[str], workdir: Path, url: str, log_path: Path,
                 env: dict[str, str] | None = None, *, parent_pid: bool = True):
        self.cmd, self.workdir, self.url, self.log_path = cmd, workdir, url, log_path
        self.env = dict(env or {})
        self.parent_pid = parent_pid
        self.proc: subprocess.Popen | None = None
        self.wanted = False  # the user wants it running; a dead process is then a crash
        self.failures = 0
        self.started_at = 0.0
        self.last_exit: int | None = None
        self.lock = threading.Lock()

    def start(self) -> None:
        with self.lock:
            self.wanted = True
            self.failures = 0
            self._spawn()

    def _spawn(self) -> None:
        if self.proc and self.proc.poll() is None:
            return
        if alive(self.url):  # someone else already serves this port; don't fight over it
            return
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "ab")
        log.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} starting gateway ---\n".encode())
        log.flush()
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0  # type: ignore[attr-defined]
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", **self.env}
        command = [*self.cmd, "--parent-pid", str(os.getpid())] if self.parent_pid else self.cmd
        self.proc = subprocess.Popen(command, cwd=self.workdir,
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     creationflags=flags, env=env)
        log.close()  # the child holds its own handle
        self.started_at = time.monotonic()

    def stop(self) -> None:
        with self.lock:
            self.wanted = False
            proc, self.proc = self.proc, None
        if proc and proc.poll() is None:
            kill_tree(proc)

    def restart(self) -> None:
        self.stop()
        self.start()

    def watch(self) -> None:
        """Called periodically: restart a crashed server, give up after repeated quick failures."""

        with self.lock:
            if not self.wanted or not self.proc:
                return
            code = self.proc.poll()
            if code is None:
                if time.monotonic() - self.started_at > STABLE_SECONDS:
                    self.failures = 0
                return
            self.last_exit = code
            self.proc = None
            self.failures += 1
            if self.failures <= MAX_RESTARTS:
                self._spawn()
            else:
                self.wanted = False

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def state(self) -> str:
        up = alive(self.url)
        if self.running():
            return "running" if up else "starting"
        if up:
            return "external"
        return "crashed" if self.failures > MAX_RESTARTS else "stopped"


class TrayState:
    """``<base>/gateway-data/tray.json``: recently used trace projects, and per profile whether it should
    run and which project it traces to. Running gateways read it (see ``STATE_ENV``) so the trace search
    covers every profile's project."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()

    def read(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _update(self, change) -> None:
        with self.lock:
            data = self.read()
            change(data)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
            os.replace(tmp, self.path)  # readers never see a half-written file

    def recent(self) -> list[str]:
        names = self.read().get("recent")
        return [n for n in names if isinstance(n, str)] if isinstance(names, list) else []

    def remember(self, name: str) -> None:
        def change(data: dict) -> None:
            names = [n for n in data.get("recent") or [] if isinstance(n, str) and n != name]
            data["recent"] = [name, *names][:MAX_RECENT]
        self._update(change)

    def profile(self, name: str) -> dict:
        entry = (self.read().get("profiles") or {}).get(name)
        return entry if isinstance(entry, dict) else {}

    def set_profile(self, name: str, **values) -> None:
        if all(self.profile(name).get(k) == v for k, v in values.items()):
            return  # polled every 2 s: don't rewrite the file for nothing

        def change(data: dict) -> None:
            profiles = data.setdefault("profiles", {})
            profiles[name] = {**(profiles.get(name) or {}), **values}
        self._update(change)


class TraceProject:
    """The W&B/Weave project one profile's new traces go to.

    The profile's own (local) project file wins; else the user-level (global) one that `llmswitchboard project`
    writes; else the config's ``trace.weave.project``. The tray only writes the profile's own file, so
    switching one profile never moves another. A running gateway picks up a change on its next request.
    """

    def __init__(self, config: Path | None, workdir: Path, state: TrayState | None = None,
                 state_dir: Path | None = None) -> None:
        from llmswitchboard.config import DEFAULT_PROJECT_FILE, LOCAL_PROJECT_NAME, load_config, state_path

        try:
            cfg = load_config(config) if config and config.is_file() else {}
        except Exception:  # noqa: BLE001 - a broken config must not take the tray down
            cfg = {}
        trace = cfg.get("trace") or {}
        self.files = {}
        local = Path(STATE_DIR) if state_dir else state_folder(workdir)  # state_path puts it in state_dir
        scopes = {"local": state_path(trace.get("local_project_file") or local / LOCAL_PROJECT_NAME, state_dir),
                  "global": Path(trace.get("project_file") or DEFAULT_PROJECT_FILE).expanduser()}
        for scope, path in scopes.items():
            self.files[scope] = path if path.is_absolute() else workdir / path  # the gateway runs in workdir
        weave = trace.get("weave")
        self.default = (weave.get("project") if isinstance(weave, dict) else None) or "llmgateway"
        self.state = state or TrayState(state_folder(workdir) / STATE_FILE)

    def saved(self, scope: str) -> str | None:
        try:
            return json.loads(self.files[scope].read_text(encoding="utf-8"))["project"] or None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def effective(self) -> tuple[str, str]:
        """(project, where it comes from: local = this profile, global = user-level, or default)."""

        for scope in ("local", "global"):
            name = self.saved(scope)
            if name:
                return name, scope
        return self.default, "default"

    def recent(self) -> list[str]:
        names = [*self.state.recent(), self.effective()[0], self.default]
        return list(dict.fromkeys(names))[:MAX_RECENT]

    def switch(self, name: str) -> str:
        """Send this profile's new traces to ``name``."""

        from llmswitchboard.tracing import normalize_project

        name = normalize_project(name)
        self._write(name)
        self.state.remember(name)
        return self.effective()[0]

    def reset(self) -> None:
        """Drop this profile's own choice (back to the global or config project)."""

        self._write(None)

    def _write(self, name: str | None) -> None:
        path = self.files["local"]
        if name:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"project": name}), encoding="utf-8")
        else:
            path.unlink(missing_ok=True)


def profile_files(base: Path) -> list[Path]:
    """The profiles in ``base``: every ``llmswitchboard*.yaml`` / ``.yml``, except ``*.example.yaml``.
    Files named ``llmgateway*`` (the project's old name) count too."""

    found = {path for name in ("llmswitchboard", legacy.NAME) for ext in ("yaml", "yml")
             for path in base.glob(f"{name}*.{ext}")}
    return sorted(p.resolve() for p in found if p.is_file() and ".example." not in p.name)


class Profile:
    """One config file: its ``serve`` child, state folder and trace project."""

    def __init__(self, path: Path, base: Path, env_file: Path, state: TrayState) -> None:
        self.path, self.base, self.env_file, self.state = path, base, env_file, state
        self.name = path.stem
        self.dir = state_folder(base) / "profiles" / self.name
        self.gateway: Gateway | None = None
        self.error: str | None = None
        self.mtime: int | None = None
        self.port: int | None = None
        self.project = TraceProject(None, self.dir, state, state_dir=self.dir)
        self.load()

    def load(self) -> None:
        """(Re)read the config: port, host and command. Takes effect at the next start."""

        from llmswitchboard.config import load_config
        from llmswitchboard.service import serve_command

        try:
            self.mtime = self.path.stat().st_mtime_ns
            server = load_config(self.path).get("server") or {}
            host = server.get("host") or "127.0.0.1"
            port = int(server.get("port") or 4001)
        except Exception as exc:  # noqa: BLE001 - shown in the menu instead
            self.error = " ".join(str(exc).split()) or type(exc).__name__
            return
        shown = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
        cmd = serve_command(port, host, str(self.path), str(self.env_file), self.dir)
        url = f"http://{shown}:{port}"
        env = {PROFILE_ENV: self.name, STATE_ENV: str(self.state.path), FOLDER_ENV: str(self.dir)}
        if self.gateway is None:
            self.gateway = Gateway(cmd, self.dir, url, self.dir / "server.log", env)
        else:
            self.gateway.cmd, self.gateway.url = cmd, url
        self.port, self.error = port, None
        self.project = TraceProject(self.path, self.dir, self.state, state_dir=self.dir)

    def changed(self) -> bool:
        try:
            return self.path.stat().st_mtime_ns != self.mtime
        except OSError:
            return False

    def running(self) -> bool:
        return self.gateway is not None and self.gateway.running()

    def state_name(self) -> str:
        if self.gateway is None:
            return "invalid"
        return self.gateway.state()


class Profiles:
    """Every profile in the base folder, with the start / stop rules the tray applies."""

    def __init__(self, base: Path, env_file: Path) -> None:
        self.base, self.env_file = base, env_file
        self.state = TrayState(state_folder(base) / STATE_FILE)
        self.items: dict[Path, Profile] = {}
        self.lock = threading.RLock()
        self.discover()

    def discover(self) -> None:
        """Pick up new, edited and deleted config files (a running profile keeps going until stopped)."""

        with self.lock:
            paths = profile_files(self.base)
            for path in paths:
                profile = self.items.get(path)
                if profile is None:
                    self.items[path] = Profile(path, self.base, self.env_file, self.state)
                elif profile.changed() and not profile.running():
                    profile.load()
            for path in [p for p, profile in self.items.items() if p not in paths and not profile.running()]:
                del self.items[path]

    def all(self) -> list[Profile]:
        with self.lock:
            return list(self.items.values())

    def conflict(self, profile: Profile) -> str | None:
        """Another profile that holds ``profile``'s port: one that runs (or is restarting) on it.

        A stopped profile holds nothing, so two configs may share a port as long as one runs at a time;
        at tray start the first in name order wins."""

        if profile.port is None:
            return None
        owner = next((p for p in self.all() if p is not profile and p.port == profile.port and p.gateway
                      and (p.running() or p.gateway.wanted)), None)
        return owner.name if owner else None

    def start(self, profile: Profile) -> str | None:
        """Start it and keep it on at the next tray start. Returns why it cannot start, if it cannot."""

        with self.lock:
            if profile.changed() and not profile.running():
                profile.load()
            if profile.gateway is None:
                return f"{profile.path.name}: {profile.error}"
            other = self.conflict(profile)
            if other:
                return f"port {profile.port} is also set in {other}; give each profile its own server.port"
            self.state.set_profile(profile.name, autostart=True)
        profile.gateway.start()
        return None

    def stop(self, profile: Profile) -> None:
        self.state.set_profile(profile.name, autostart=False)
        if profile.gateway is not None:
            profile.gateway.stop()

    def restart(self, profile: Profile) -> str | None:
        """Stop, reload the config (its port may have changed), start."""

        if profile.gateway is not None:
            profile.gateway.stop()
        with self.lock:
            profile.load()
        return self.start(profile)

    def autostart(self) -> list[str]:
        """Start every profile that was on when the tray last ran (all of them the first time)."""

        problems = []
        for profile in self.all():
            if self.state.profile(profile.name).get("autostart", True):
                problem = self.start(profile)
                if problem:
                    problems.append(problem)
        return problems

    def watch(self) -> None:
        for profile in self.all():
            if profile.gateway is not None:
                profile.gateway.watch()
            if profile.gateway is not None:  # tell running gateways which project each profile uses
                self.state.set_profile(profile.name, project=profile.project.effective()[0])

    def stop_all(self, remember: bool = False) -> None:
        for profile in self.all():
            if remember:
                self.stop(profile)
            elif profile.gateway is not None:
                profile.gateway.stop()

    def search_url(self) -> str | None:
        """Trace search of a running profile (any of them searches every profile's traces)."""

        running = [p for p in self.all() if p.running() and p.gateway and alive(p.gateway.url)]
        return running[0].gateway.url + "/traces" if running else None


def ask_text(title: str, prompt: str, initial: str = "") -> str | None:
    """A small always-on-top text box (pystray menus cannot take typed input)."""

    import tkinter as tk
    from tkinter import simpledialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        return simpledialog.askstring(title, prompt, initialvalue=initial, parent=root)
    finally:
        root.destroy()


def make_image(color: tuple[int, int, int]):
    from PIL import Image, ImageDraw

    size = 64
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((4, 4, size - 4, size - 4), fill=(*color, 255), outline=(255, 255, 255, 255), width=4)
    draw.rectangle((22, 28, 42, 36), fill=(255, 255, 255, 255))  # a simple gateway "bar"
    draw.rectangle((28, 18, 36, 46), fill=(255, 255, 255, 255))
    return image


def overall(states: list[tuple[str, bool]]) -> str:
    """Icon state from (profile state, wanted) pairs."""

    if any(state in {"crashed", "invalid"} and wanted for state, wanted in states):
        return "crashed"
    if any(state == "starting" for state, _ in states):
        return "starting"
    if any(state == "running" for state, _ in states):
        return "running"
    return "stopped"


def search_gateway(base: Path, env_file: Path, port: int) -> Gateway | None:
    """The ``llmswitchboard search`` child for all profiles in ``base``, or None when ``port`` is 0."""

    from llmswitchboard.service import serve_command

    if not port:
        return None
    folder = state_folder(base) / "search"
    cmd = serve_command(port, "127.0.0.1", None, str(env_file), base, command="search")
    return Gateway(cmd, folder, f"http://127.0.0.1:{port}", folder / "search.log")


def subscription_proxy(base: Path, env_file: Path, profiles: Profiles) -> Gateway | None:
    """Create the local proxy when a profile enables Claude subscriptions."""

    from llmswitchboard.config import load_config

    for profile in profiles.all():
        try:
            enabled = bool((load_config(profile.path).get("subscription") or {}).get("enabled"))
        except Exception:  # a profile error is reported by the profile itself
            enabled = False
        if enabled:
            from llmswitchboard.service import proxy_command

            folder = state_folder(base) / "proxy"
            config = state_folder(base) / "litellm_proxy.yaml"
            cmd = proxy_command(base, env_file, config)
            return Gateway(cmd, folder, "http://127.0.0.1:4000", folder / "proxy.log",
                           parent_pid=False)
    return None


def sync_proxy_keys() -> None:
    """A single-user proxy has no virtual-key database, so its master key must match the gateway key
    exactly. Keep all aliases synchronized for the children."""

    gateway_key = os.environ.get("LLMSWITCHBOARD_API_KEY", "")
    if gateway_key:
        os.environ["LITELLM_PROXY_API_KEY"] = gateway_key
        os.environ["LITELLM_MASTER_KEY"] = gateway_key


def run_foreground(base: Path, env_file: Path, search_port: int = 3999, only: list[str] | None = None,
                   out: Any = None, stop: threading.Event | None = None) -> int:
    """``llmswitchboard run``: the tray without an icon or anything installed. Starts every profile in ``base``
    (or the ``only`` ones, by name), trace search and, if a profile needs it, the subscription proxy, each
    set up exactly as the tray does; prints their state as it changes, restarts crashed ones, and stops them
    all on Ctrl+C (or when ``stop`` is set). Returns 1 when nothing could start."""

    import sys

    out = out or sys.stdout

    def say(text: str) -> None:
        print(text, file=out, flush=True)

    profiles = Profiles(base.resolve(), env_file.resolve())
    chosen = profiles.all()
    if only:
        names = {p.name for p in chosen}
        missing = [n for n in only if n not in names]
        if missing:
            say(f"error: no profile named {', '.join(missing)} in {profiles.base} (have: {', '.join(sorted(names)) or 'none'})")
            return 2
        chosen = [p for p in chosen if p.name in only]
    if not chosen:
        say(f"error: no llmswitchboard*.yaml in {profiles.base} (use --base-dir to point at the folder that holds your configs)")
        return 2
    sync_proxy_keys()
    named = [("subscription proxy", subscription_proxy(profiles.base, profiles.env_file, profiles)),
             ("trace search", search_gateway(profiles.base, profiles.env_file, search_port))]
    named = [(name, g) for name, g in named if g is not None]
    helpers = [g for _, g in named]
    for gateway in helpers:
        gateway.start()
    started = []
    for profile in chosen:
        if profile.gateway is None:
            say(f"  {profile.name}: invalid config: {profile.error}")
            continue
        other = profiles.conflict(profile)
        if other:
            say(f"  {profile.name}: not started, port {profile.port} is also used by {other}")
            continue
        profile.gateway.start()  # unlike the tray menu, this does not change what the tray starts next time
        started.append(profile)
    if not started:
        for gateway in helpers:
            gateway.stop()
        return 1

    def label(gateway: Gateway) -> str:
        return LABELS.get(gateway.state(), gateway.state())

    rows = [(p.name, p.gateway, p.gateway.log_path) for p in started]
    rows += [(name, g, g.log_path) for name, g in named]
    say(f"LLMSwitchboard: {len(started)} profile(s) from {profiles.base}. Ctrl+C stops everything.")
    for name, gateway, log in rows:
        say(f"  {name:<20} {gateway.url:<24} log: {log}")
    stop = stop or threading.Event()
    last: dict[str, str] = {}
    try:
        while not stop.wait(2.0):
            for gateway in [p.gateway for p in started] + helpers:
                gateway.watch()
            for name, gateway, log in rows:
                state = label(gateway)
                if last.get(name) != state:
                    last[name] = state
                    say(f"  {time.strftime('%H:%M:%S')} {name}: {state}" + (f" (see {log})" if gateway.state() == "crashed" else ""))
    except KeyboardInterrupt:
        pass
    finally:
        say("stopping...")
        for profile in started:
            profile.gateway.stop()
        for gateway in helpers:
            gateway.stop()
        say("stopped.")
    return 0


def run_tray(base: Path, env_file: Path, search_port: int = 3999) -> int:
    """Run one tray icon that controls every ``llmswitchboard*.yaml`` profile in ``base`` and their trace search."""

    try:
        import pystray
    except ImportError as exc:
        raise RuntimeError(f"install llmswitchboard[tray] ({exc})") from exc

    profiles = Profiles(base.resolve(), env_file.resolve())
    search = search_gateway(profiles.base, profiles.env_file, search_port)
    sync_proxy_keys()
    proxy = subscription_proxy(profiles.base, profiles.env_file, profiles)
    images = {state: make_image(color) for state, color in COLORS.items()}
    done = threading.Event()
    shown = {"signature": None}
    states: dict[str, str] = {}  # profile name -> state at the last refresh (menu callbacks read this)
    search_state = {"value": "stopped"}  # the search service's state at the last refresh

    def notify(icon, text: str, title: str = "LLMSwitchboard") -> None:
        try:
            icon.notify(text[:250], title)
        except Exception:  # noqa: BLE001 - notifications are best effort
            pass

    def refresh(icon) -> None:
        profiles.discover()
        profiles.watch()
        if proxy is not None:
            proxy.watch()
        if search is not None:
            search.watch()
            search_state["value"] = search.state()
        items = profiles.all()
        states.clear()
        states.update({p.name: p.state_name() for p in items})
        signature = (search_state["value"],) + tuple(
            (p.name, states[p.name], p.port, p.error, p.project.effective(), p.changed()) for p in items)
        if signature == shown["signature"]:
            return
        shown["signature"] = signature
        state = overall([(states[p.name], bool(p.gateway and p.gateway.wanted)) for p in items])
        running = sum(s in {"running", "starting"} for s in states.values())
        icon.icon = images[state]
        icon.title = f"LLMSwitchboard: {running}/{len(items)} profiles running"[:127]
        icon.menu = build_menu()
        icon.update_menu()

    def in_background(icon, action) -> None:
        def run() -> None:
            try:
                problem = action()
            except ValueError as exc:
                problem = str(exc)
            if problem:
                notify(icon, problem)
            shown["signature"] = None
            refresh(icon)
        threading.Thread(target=run, daemon=True).start()

    def profile_menu(profile: Profile) -> tuple:
        state = states.get(profile.name, "stopped")
        items = []
        if profile.error:
            items.append(pystray.MenuItem(f"Config error: {profile.error[:80]}", None, enabled=False))
        if profile.changed() and profile.running():
            items.append(pystray.MenuItem("Config changed: restart to apply", None, enabled=False))
        if profile.gateway is not None:
            url = profile.gateway.url
            items += [
                pystray.MenuItem(url, None, enabled=False),
                pystray.MenuItem("Start", lambda icon, _i: in_background(icon, lambda: profiles.start(profile)),
                                 enabled=state in {"stopped", "crashed"}),
                pystray.MenuItem("Stop", lambda icon, _i: in_background(icon, lambda: profiles.stop(profile)),
                                 enabled=state in {"running", "starting"}),
                pystray.MenuItem("Restart", lambda icon, _i: in_background(icon, lambda: profiles.restart(profile)),
                                 enabled=state in {"running", "starting", "crashed"}),
                pystray.Menu.SEPARATOR,
            ]
        project = profile.project
        name, scope = project.effective()
        where = {"local": "this profile", "global": "user-wide", "default": "config"}[scope]

        def pick(choice: str):
            return lambda icon, _i: in_background(icon, lambda: (project.switch(choice), None)[1])

        def other(icon, _i) -> None:
            def run() -> None:
                choice = ask_text(f"Trace project · {profile.name}", "W&B/Weave project for new traces:",
                                  project.effective()[0])
                if choice and choice.strip():
                    in_background(icon, lambda: (project.switch(choice), None)[1])
            threading.Thread(target=run, daemon=True).start()

        choices = [pystray.MenuItem(n, pick(n), checked=lambda _i, n=n: project.effective()[0] == n, radio=True)
                   for n in project.recent()]
        choices += [pystray.MenuItem("Other project…", other), pystray.Menu.SEPARATOR,
                    pystray.MenuItem("Clear this profile's choice",
                                     lambda icon, _i: in_background(icon, project.reset),
                                     enabled=scope == "local")]
        items += [
            pystray.MenuItem(f"Trace project: {name} ({where})", pystray.Menu(*choices)),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Open log", lambda _icon, _i: _open_path(profile.dir / "server.log"),
                             enabled=(profile.dir / "server.log").is_file()),
            pystray.MenuItem("Open config", lambda _icon, _i: _open_path(profile.path)),
            pystray.MenuItem("Open state folder", lambda _icon, _i: _open_path(profile.dir),
                             enabled=profile.dir.is_dir()),
        ]
        return tuple(items)

    def title(profile: Profile) -> str:
        port = f":{profile.port}" if profile.port else ""
        state = states.get(profile.name, "stopped")
        conflict = profiles.conflict(profile) if state == "stopped" else None
        text = f"port taken by {conflict}" if conflict else LABELS.get(state, state)
        return f"{profile.name} {port} — {text}"

    def search_url() -> str | None:
        if search is not None and search_state["value"] in {"running", "external"}:
            return search.url + "/traces"
        return profiles.search_url()  # search service off or down: a running gateway's own page

    def open_search(_icon=None, _item=None) -> None:
        url = search_url()
        if url:
            webbrowser.open(url)

    def search_menu() -> list:
        if search is None:
            return []
        state = search_state["value"]
        text = LABELS.get(state, state)
        return [pystray.MenuItem(f"Trace search :{search_port} — {text}", pystray.Menu(
            pystray.MenuItem(search.url + "/traces", None, enabled=False),
            pystray.MenuItem("Start", lambda icon, _i: in_background(icon, search.start),
                             enabled=state in {"stopped", "crashed"}),
            pystray.MenuItem("Stop", lambda icon, _i: in_background(icon, search.stop),
                             enabled=state in {"running", "starting"}),
            pystray.MenuItem("Restart", lambda icon, _i: in_background(icon, search.restart),
                             enabled=state in {"running", "starting", "crashed"}),
            pystray.MenuItem("Open log", lambda _icon, _i: _open_path(search.log_path),
                             enabled=search.log_path.is_file()),
        ))]

    def build_menu():
        items = profiles.all()
        menu = [
            pystray.MenuItem("Open trace search (all profiles)", open_search, default=True,
                             enabled=lambda _i: search_url() is not None),
            *search_menu(),
            pystray.Menu.SEPARATOR,
        ]
        if not items:
            menu.append(pystray.MenuItem(f"No llmswitchboard*.yaml in {profiles.base}", None, enabled=False))
        for profile in items:
            menu.append(pystray.MenuItem(title(profile), pystray.Menu(*profile_menu(profile))))
        menu += [
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Start all", lambda icon, _i: in_background(icon, lambda: "\n".join(
                filter(None, (profiles.start(p) for p in profiles.all()))) or None)),
            pystray.MenuItem("Stop all", lambda icon, _i: in_background(
                icon, lambda: profiles.stop_all(remember=True))),
            pystray.MenuItem("Open folder", lambda _icon, _i: _open_path(profiles.base)),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit (stops all profiles)", quit_),
        ]
        return pystray.Menu(*menu)

    def quit_(icon, _item) -> None:
        done.set()
        profiles.stop_all()  # not remembered: the same profiles come back at the next start
        if search is not None:
            search.stop()
        if proxy is not None:
            proxy.stop()
        icon.stop()

    icon = pystray.Icon("llmswitchboard", images["stopped"], "LLMSwitchboard", build_menu())

    def setup(icon) -> None:
        icon.visible = True
        if search is not None:
            search.start()
        if proxy is not None:
            proxy.start()
        problems = profiles.autostart()
        if problems:
            notify(icon, "\n".join(problems), "Some profiles did not start")
        refresh(icon)
        while not done.wait(2):
            refresh(icon)

    try:
        icon.run(setup=setup)
    finally:
        profiles.stop_all()
        if search is not None:
            search.stop()
        if proxy is not None:
            proxy.stop()
    return 0
