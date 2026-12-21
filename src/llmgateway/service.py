"""Run ``llmgateway serve`` in the background: a systemd user unit on Linux, a Task Scheduler task on Windows.

The Windows task starts at boot (as SYSTEM-less current user, with restart on failure) and needs no extra
packages; a true Windows service would need pywin32 or NSSM.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

NAME = "llmgateway"


def serve_command(port: int, host: str, config: str | None, env_file: str | None) -> list[str]:
    """Absolute-path command line, so the service doesn't depend on the shell's cwd or PATH."""

    cmd = [sys.executable, "-m", "llmgateway.cli", "serve", "--port", str(port), "--host", host]
    if config:
        cmd += ["--config", str(Path(config).resolve())]
    if env_file:
        cmd += ["--env-file", str(Path(env_file).resolve())]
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


def windows_task_xml(cmd: list[str], workdir: Path) -> str:
    from xml.sax.saxutils import escape

    args = subprocess.list2cmdline(cmd[1:])
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.4" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <Triggers><LogonTrigger><Enabled>true</Enabled></LogonTrigger></Triggers>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <RestartOnFailure><Interval>PT1M</Interval><Count>999</Count></RestartOnFailure>
  </Settings>
  <Actions><Exec><Command>{escape(cmd[0])}</Command><Arguments>{escape(args)}</Arguments>
    <WorkingDirectory>{escape(str(workdir))}</WorkingDirectory></Exec></Actions>
</Task>"""


def manage(action: str, cmd: list[str], workdir: Path) -> int:
    if os.name == "nt":
        if action == "install":
            xml = Path(os.environ.get("TEMP", ".")) / f"{NAME}-task.xml"
            xml.write_text(windows_task_xml(cmd, workdir), encoding="utf-16")
            code = _run(["schtasks", "/Create", "/F", "/TN", NAME, "/XML", str(xml)])
            return code or _run(["schtasks", "/Run", "/TN", NAME])
        verb = {"uninstall": ["/End", "/TN", NAME], "start": ["/Run", "/TN", NAME], "stop": ["/End", "/TN", NAME],
                "status": ["/Query", "/TN", NAME, "/V", "/FO", "LIST"]}[action]
        if action == "uninstall":
            _run(["schtasks", *verb])
            return _run(["schtasks", "/Delete", "/F", "/TN", NAME])
        return _run(["schtasks", *verb])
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
