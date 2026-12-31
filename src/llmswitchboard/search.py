"""``llmswitchboard search``: one trace search page for every gateway profile, independent of the gateways.

Serves the same page and API as a gateway's ``/traces`` (``/``, ``/traces``, ``/v1/admin/traces``,
``/v1/admin/project``) but needs no gateway running. It searches every W&B/Weave project the tray's profiles
trace to (``<base>/gateway-data/tray.json``), the projects named in the profiles' configs, and every project of
the W&B entity. Like the gateways it needs no key from this machine; other machines send
``Authorization: Bearer $LLMSWITCHBOARD_API_KEY``.
"""

import asyncio
import json
import logging
import secrets
import threading
from pathlib import Path
from typing import Any

from llmswitchboard.folders import state_folder

DEFAULT_PORT = 3999
log = logging.getLogger("llmswitchboard.search")


def has_wandb_key() -> bool:
    """True when W&B has a key without asking: ``WANDB_API_KEY``, or a saved ``wandb login`` (netrc)."""

    import netrc
    import os

    if os.environ.get("WANDB_API_KEY"):
        return True
    names = [os.environ["NETRC"]] if os.environ.get("NETRC") else []
    names += [str(Path.home() / name) for name in ("_netrc", ".netrc")]
    for name in names:
        try:
            if netrc.netrc(name).authenticators("api.wandb.ai"):
                return True
        except (OSError, netrc.NetrcParseError):
            continue
    return False


def known_projects(base: Path) -> "tuple[list[str], list[str], str | None]":
    """(profile names, projects, W&B entity) from the tray state and the profiles' configs in ``base``."""

    from llmswitchboard.config import load_config
    from llmswitchboard.tray import STATE_FILE, profile_files

    profiles: list[str] = []
    projects: list[str] = []
    entity = None
    for path in profile_files(base):
        profiles.append(path.stem)
        try:
            weave = (load_config(path).get("trace") or {}).get("weave")
        except Exception:  # noqa: BLE001 - a broken profile must not break the search
            continue
        if isinstance(weave, dict):
            projects.append(weave.get("project") or "llmgateway")
            entity = entity or weave.get("entity")
        elif weave:
            projects.append("llmgateway")
    try:
        state = json.loads((state_folder(base) / STATE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    state = state if isinstance(state, dict) else {}
    found = state.get("profiles") if isinstance(state.get("profiles"), dict) else {}
    for name, entry in found.items():
        profiles.append(name)
        if isinstance(entry, dict) and isinstance(entry.get("project"), str):
            projects.insert(0, entry["project"])
    recent = state.get("recent") if isinstance(state.get("recent"), list) else []
    projects += [n for n in recent if isinstance(n, str)]
    return (sorted(set(profiles)), list(dict.fromkeys(p for p in projects if p)), entity)


def local_databases(base: Path) -> dict[str, Path]:
    """Discover the gateway database and each tray profile's database under the base directory."""

    paths = [state_folder(base) / "traces.sqlite"]
    paths += list((state_folder(base) / "profiles").glob("*/traces.sqlite"))
    result = {}
    for path in paths:
        if path.is_file():
            name = path.parent.name if path.parent.parent.name == "profiles" else base.name
            result[f"local:{name}"] = path
    return result


def create_search_app(base: Path, key: "str | None", open_client=None):
    # No ``from __future__ import annotations`` here: FastAPI must see the real ``Request`` type.
    """The search app for the profiles in ``base``. ``open_client(project, entity)`` opens the Weave client
    the searches share (default ``weave.init``, read-only use)."""

    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse, JSONResponse, Response

    from llmswitchboard.responses import is_local
    from llmswitchboard.traceview import ProjectReaders, render, search
    from llmswitchboard.webui import PAGE

    def error(message: str, status: int):
        return JSONResponse({"error": {"message": message, "type": "search_error"}}, status)

    if open_client is None:
        def open_client(project: str, entity: "str | None") -> Any:
            import weave

            if not has_wandb_key():  # weave.init would wait forever for a key typed into a hidden console
                raise RuntimeError("no W&B key: put WANDB_API_KEY in the .env of the profiles folder "
                                   "(or run `wandb login`)")

            return weave.init(f"{entity}/{project}" if entity else project,
                              settings={"implicitly_patch_integrations": False})

    live: dict[str, Any] = {}
    lock = threading.Lock()
    local = local_databases(base)
    from llmswitchboard.traceview import LocalTraceReader, matcher
    local_readers = {name: LocalTraceReader(path) for name, path in local.items()}

    def refresh_local() -> dict[str, Any]:
        for name, path in local_databases(base).items():
            if name not in local_readers:
                local_readers[name] = LocalTraceReader(path)
        return local_readers

    def client() -> Any:
        with lock:
            if "client" not in live:
                _, projects, entity = known_projects(base)
                live["client"] = open_client(projects[0] if projects else "llmgateway", entity)
            return live["client"]

    readers = ProjectReaders(client)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def authenticate(request: Request, call_next):
        if request.method == "GET" and request.url.path in ("/", "/traces"):
            return HTMLResponse(PAGE)
        if is_local(request.client.host if request.client else None):
            return await call_next(request)
        if not key or not secrets.compare_digest(request.headers.get("authorization", "").encode(),
                                                 f"Bearer {key}".encode()):
            return error("Invalid key", 401)
        return await call_next(request)

    @app.get("/v1/admin/project")
    def get_project():
        profiles, projects, _ = known_projects(base)
        return {"project": None, "default": None, "profile": None, "profiles": profiles,
                "scopes": [], "recent": [*local, *projects]}

    @app.get("/v1/admin/traces")
    async def search_traces(request: Request):
        q = request.query_params
        readers_now = refresh_local()
        if readers_now:
            try:
                keep = matcher(q.get("q") or None, q.get("model") or None, q.get("status") or None,
                               q.get("since") or None, float(q["min_cost"]) if q.get("min_cost") else None,
                               q.get("incoming_port") or None, q.get("source_port") or None,
                               q.get("profile") or None)
                limit, scan = int(q.get("limit") or 20), int(q.get("scan") or 3000)
                requested = (q.get("project") or "").strip()
                names = [requested] if requested in readers_now else list(readers_now)
                rows = []
                for name in names:
                    rows.extend({**row, "project": name} for row in readers_now[name].rows(keep, limit, scan))
                rows.sort(key=lambda row: row.get("started_at") or "", reverse=True)
                rows = rows[:limit]
            except (ValueError, TypeError) as exc:
                return error(f"Bad query: {exc}", 400)
            if q.get("format") == "html":
                return HTMLResponse(render("*", rows))
            return Response(json.dumps({"project": "*", "count": len(rows), "traces": rows}, default=str),
                            media_type="application/json")
        try:
            await asyncio.to_thread(client)
        except Exception as exc:  # noqa: BLE001 - e.g. no WANDB_API_KEY
            log.warning("could not open Weave", exc_info=True)
            return error(f"Could not open W&B Weave: {exc}", 502)
        try:
            project, rows = await asyncio.to_thread(search, readers, q, known_projects(base)[1])
        except ValueError as exc:
            return error(f"Bad query: {exc}", 400)
        if q.get("format") == "html":
            return HTMLResponse(render(project, rows))
        return Response(json.dumps({"project": project, "count": len(rows), "traces": rows}, default=str),
                        media_type="application/json")

    @app.get("/v1/admin/trace")
    async def trace_content(request: Request):
        """One request's prompt and response (HTML), loaded by the trace page when it comes into view."""
        from llmswitchboard.traceview import detail

        project = request.query_params.get("project", "")
        if project in refresh_local():
            call_id = request.query_params.get("id", "")
            if not call_id or not all(c.isalnum() or c == "-" for c in call_id):
                return error("Bad call id", 400)
            page = local_readers[project].content(call_id)
            return error("No such trace", 404) if page is None else HTMLResponse(page)
        try:
            page = await asyncio.to_thread(detail, readers, request.query_params)
        except ValueError as exc:
            return error(f"Bad query: {exc}", 400)
        except Exception:  # noqa: BLE001
            log.warning("could not load trace content", exc_info=True)
            return error("Could not load the trace", 502)
        return error("No such trace", 404) if page is None else HTMLResponse(page)

    return app
