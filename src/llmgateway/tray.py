"""System tray icon that runs ``llmgateway serve`` as a hidden child process and controls it.

Menu: open trace search, start / stop / restart, open the log or the working folder, quit.
The icon is green while the gateway answers, amber while it starts, red when it is down.
A crashed server is restarted (up to MAX_RESTARTS quick failures in a row).
Needs ``llmgateway[tray]`` (pystray + Pillow).
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
import webbrowser
from pathlib import Path

MAX_RESTARTS = 5
STABLE_SECONDS = 60  # a server that stayed up this long resets the failure count

COLORS = {"running": (46, 160, 67), "starting": (219, 154, 4), "external": (56, 132, 244),
          "stopped": (140, 140, 140), "crashed": (207, 34, 46)}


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


class Gateway:
    """The ``serve`` child process plus the state the tray shows."""

    def __init__(self, cmd: list[str], workdir: Path, url: str, log_path: Path):
        self.cmd, self.workdir, self.url, self.log_path = cmd, workdir, url, log_path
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
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "ab")
        log.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} starting gateway ---\n".encode())
        log.flush()
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0  # type: ignore[attr-defined]
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        self.proc = subprocess.Popen([*self.cmd, "--parent-pid", str(os.getpid())], cwd=self.workdir,
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     creationflags=flags, env=env)
        log.close()  # the child holds its own handle
        self.started_at = time.monotonic()

    def stop(self) -> None:
        with self.lock:
            self.wanted = False
            proc, self.proc = self.proc, None
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()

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

    def state(self) -> str:
        running = self.proc is not None and self.proc.poll() is None
        up = alive(self.url)
        if running:
            return "running" if up else "starting"
        if up:
            return "external"
        return "crashed" if self.failures > MAX_RESTARTS else "stopped"


LABELS = {"running": "running", "starting": "starting…", "stopped": "stopped",
          "external": "running (started outside the tray)", "crashed": "crashed, see the log"}


def make_image(color: tuple[int, int, int]):
    from PIL import Image, ImageDraw

    size = 64
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((4, 4, size - 4, size - 4), fill=(*color, 255), outline=(255, 255, 255, 255), width=4)
    draw.rectangle((22, 28, 42, 36), fill=(255, 255, 255, 255))  # a simple gateway "bar"
    draw.rectangle((28, 18, 36, 46), fill=(255, 255, 255, 255))
    return image


def run_tray(cmd: list[str], workdir: Path, host: str, port: int) -> int:
    try:
        import pystray
    except ImportError as exc:
        raise RuntimeError(f"install llmgateway[tray] ({exc})") from exc

    shown = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    url = f"http://{shown}:{port}"
    gateway = Gateway(cmd, workdir, url, workdir / ".llmgateway" / "server.log")
    images = {state: make_image(color) for state, color in COLORS.items()}
    current = {"state": ""}
    done = threading.Event()

    def label(_item=None) -> str:
        return f"Gateway :{port} — {LABELS.get(current['state'], current['state'])}"

    def is_up(_item=None) -> bool:
        return current["state"] in {"running", "starting", "external"}

    def ours(_item=None) -> bool:
        return current["state"] in {"running", "starting"}

    def act(fn):
        def handler(icon, _item):
            threading.Thread(target=lambda: (fn(), refresh(icon)), daemon=True).start()
        return handler

    def refresh(icon) -> None:
        gateway.watch()
        state = gateway.state()
        if state != current["state"]:
            current["state"] = state
            icon.icon = images[state]
            icon.title = label()
            icon.update_menu()

    def quit_(icon, _item) -> None:
        done.set()
        gateway.stop()
        icon.stop()

    menu = pystray.Menu(
        pystray.MenuItem(label, None, enabled=False),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Open trace search", lambda: webbrowser.open(url + "/traces"), default=True,
                         enabled=is_up),
        pystray.MenuItem("Start", act(gateway.start), enabled=lambda _i: not is_up()),
        pystray.MenuItem("Stop", act(gateway.stop), enabled=ours),
        pystray.MenuItem("Restart", act(gateway.restart), enabled=ours),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Open log", lambda: _open_path(gateway.log_path), enabled=lambda _i: gateway.log_path.is_file()),
        pystray.MenuItem("Open folder", lambda: _open_path(workdir)),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Quit (stops the gateway)", quit_),
    )
    icon = pystray.Icon("llmgateway", images["stopped"], f"Gateway :{port}", menu)

    def setup(icon) -> None:
        icon.visible = True
        gateway.start()
        while not done.wait(2):
            refresh(icon)

    try:
        icon.run(setup=setup)
    finally:
        gateway.stop()
    return 0
