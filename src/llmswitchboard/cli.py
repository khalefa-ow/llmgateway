"""``llmswitchboard quote MODEL`` — list routes for a model, cheapest first."""

from __future__ import annotations

import argparse
import json
import os
import sys
import html
from dataclasses import replace
from pathlib import Path

from llmswitchboard.catalog import JsonFetcher
from llmswitchboard.legacy import adopt_env
from llmswitchboard.selector import DEFAULT_PROVIDERS, NoOfferError, RouteSelector, SelectionPolicy


def load_env_file(path: str | Path) -> int:
    """Load KEY=VALUE lines into os.environ without overriding existing variables."""

    file = Path(path)
    if not file.is_file():
        return 0
    loaded = 0
    # utf-8-sig: Notepad and Windows PowerShell save a byte-order mark, which would otherwise
    # become part of the first key ("\ufeffLLMSWITCHBOARD_API_KEY") and leave that key unset.
    for line in file.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        key, value = key.strip(), value.strip().strip("\"'")
        if value and key not in os.environ:
            os.environ[key] = value
            loaded += 1
    adopt_env()
    return loaded


def exit_with_parent(pid: int) -> None:
    """End this process when ``pid`` exits, so the tray's `serve` child never outlives the tray."""

    import threading
    import time

    def wait() -> None:
        if os.name == "nt":
            import ctypes

            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE; 0 means it is already gone
            if handle:
                kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)
            # Take our own children (wandb-core and its monitor) down too; /T includes this process.
            import subprocess

            subprocess.run(["taskkill", "/PID", str(os.getpid()), "/T", "/F"], capture_output=True,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            while os.getppid() == pid:
                time.sleep(2)
        os._exit(0)

    threading.Thread(target=wait, daemon=True, name="exit-with-parent").start()


def server_options(config_path: str | None, host: str | None, port: int | None) -> tuple[str, int]:
    """Resolve server defaults from config; explicit command-line values win."""

    from llmswitchboard.config import load_config

    config = load_config(config_path) if config_path and Path(config_path).is_file() else {}
    server = config.get("server") or {}
    return host or server.get("host") or "127.0.0.1", port or server.get("port") or 4001


def _utf8_stdio() -> None:
    """Windows pipes/redirects default to the ANSI code page (cp1252), which can't encode prompts or "…".

    Started without a console (the tray at logon) there are no streams at all; uvicorn and print to stderr
    need some, so output is discarded then."""

    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
    for stream in (sys.stdout, sys.stderr):
        if (getattr(stream, "encoding", "") or "").lower().replace("-", "") != "utf8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def gateway_url(url: str | None, port: int | None) -> str | None:
    """Base URL of a running gateway: --url as given, or --port on this machine."""

    if url:
        return url.rstrip("/")
    return f"http://127.0.0.1:{port}" if port else None


def gateway_request(base: str, path: str, body: dict | None = None, raw: bool = False):
    """Call a running gateway's admin API with $LLMSWITCHBOARD_API_KEY."""

    import urllib.request

    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        base + path, data=data, method="PUT" if data else "GET",
        headers={"Authorization": f"Bearer {os.getenv('LLMSWITCHBOARD_API_KEY', '')}",
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        text = resp.read().decode("utf-8")
        return text if raw else json.loads(text)


def main(argv: list[str] | None = None) -> int:
    _utf8_stdio()
    parser = argparse.ArgumentParser(prog="llmswitchboard")
    sub = parser.add_subparsers(dest="command", required=True)
    quote = sub.add_parser("quote", help="rank routes for a model by estimated cost")
    quote.add_argument("model", help="model name, or a regular expression with --regex")
    quote.add_argument("--regex", action="store_true", help="MODEL is a case-insensitive regex searched in model ids")
    quote.add_argument("--all", action="store_true", help="no filters: every provider, host, quantization, variant, key")
    quote.add_argument("--limit", type=int, default=0, help="show only the N cheapest (per group with --group-by-quant)")
    quote.add_argument("--group-by-quant", action="store_true", help="one section per quantization, cheapest group first")
    quote.add_argument("--input-tokens", type=int, default=1000)
    quote.add_argument("--output-tokens", type=int, default=200)
    quote.add_argument(
        "--providers", default=",".join(DEFAULT_PROVIDERS), help="comma list, or 'all'"
    )
    quote.add_argument("--ignore-credentials", action="store_true", help="include routes without API keys")
    quote.add_argument("--allow-quantized", action="store_true", help="include fp4/int4/fp6/int8 endpoints")
    quote.add_argument("--allow-variant", action="append", default=[], help="e.g. free, batch")
    quote.add_argument("--refresh", action="store_true", help="bypass the catalog TTL cache")
    quote.add_argument("--show-rejected", action="store_true")
    quote.add_argument("--json", action="store_true")
    quote.add_argument("--env-file", default=".env", help="loaded if present; never overrides the environment")
    proxy = sub.add_parser("proxy", help="run the bundled LiteLLM proxy for Claude/Codex subscriptions")
    proxy.add_argument("--host", default="127.0.0.1")
    proxy.add_argument("--port", type=int, default=4000)
    proxy.add_argument("--config", help="where to write the proxy config (default: gateway-data/litellm_proxy.yaml)")
    proxy.add_argument("--write-config-only", action="store_true", help="write the config and exit")
    proxy.add_argument("--env-file", default=".env", help="loaded if present; never overrides the environment")
    proxy_server = sub.add_parser("proxy-server", help=argparse.SUPPRESS)
    proxy_server.add_argument("litellm_args", nargs=argparse.REMAINDER)
    serve = sub.add_parser("serve", help="serve the Responses API on localhost")
    serve.add_argument("--model", action="append", help="optionally restrict requested model IDs (repeatable)")
    serve.add_argument("--host", help="0.0.0.0 to reach it from Windows/other machines")
    serve.add_argument("--port", type=int)
    serve.add_argument("--config")
    serve.add_argument("--env-file", default=".env")
    serve.add_argument("--policy-file", help="routing policy override")
    serve.add_argument("--parent-pid", type=int, help=argparse.SUPPRESS)  # exit when this process (the tray) dies
    run = sub.add_parser("run", help="run every llmswitchboard*.yaml profile in --base-dir in this terminal, plus "
                                     "trace search, with nothing installed (no tray icon, no startup entry, no "
                                     "service); Ctrl+C stops them all")
    run.add_argument("--base-dir", default=".", help="folder that holds the llmswitchboard*.yaml profiles and .env")
    run.add_argument("--env-file", default=".env", help="relative to --base-dir; provider keys for every profile")
    run.add_argument("--profile", action="append", metavar="NAME",
                     help="run only this profile (file name without .yaml); repeat for several")
    run.add_argument("--search-port", type=int, default=3999, help="port of the trace search; 0 turns it off")
    tray = sub.add_parser("tray", help="one tray icon that runs and controls every llmswitchboard*.yaml profile "
                                       "in --base-dir (each with its own log, traces, cache and trace project)")
    tray.add_argument("--base-dir", help="folder that holds the llmswitchboard*.yaml profiles and .env; remembered on Windows")
    tray.add_argument("--env-file", default=".env", help="relative to --base-dir; provider keys for every profile")
    tray.add_argument("--search-port", type=int, default=3999,
                      help="port of the trace search for all profiles (`llmswitchboard search`); 0 turns it off")
    search = sub.add_parser("search", help="trace search page for every profile in --base-dir (no gateway needed)")
    search.add_argument("--base-dir", default=".", help="folder that holds the llmswitchboard*.yaml profiles")
    search.add_argument("--host", default="127.0.0.1")
    search.add_argument("--port", type=int, default=3999)
    search.add_argument("--env-file", default=".env", help="relative to --base-dir; WANDB_API_KEY")
    search.add_argument("--parent-pid", type=int, help=argparse.SUPPRESS)
    service = sub.add_parser("service", help="run every llmswitchboard*.yaml profile in --base-dir in the background, "
                                             "plus trace search: on Windows one tray icon started at logon (no admin "
                                             "needed), on Linux one systemd user unit per profile")
    service.add_argument("action", choices=["install", "uninstall", "start", "stop", "restart", "status", "print"])
    service.add_argument("--port", type=int, help=argparse.SUPPRESS)  # older single-gateway service; ignored
    service.add_argument("--host", help=argparse.SUPPRESS)
    service.add_argument("--config", help=argparse.SUPPRESS)
    service.add_argument("--base-dir", help="the folder holding llmswitchboard*.yaml and .env; remembered on Windows")
    service.add_argument("--env-file", default=".env", help="holds LLMSWITCHBOARD_API_KEY and provider keys")
    service.add_argument("--search-port", type=int, default=3999,
                         help="port of the trace search for all profiles; 0 turns it off")
    trace_last = sub.add_parser("trace-last", help="show the most recent traced run")
    trace_last.add_argument("--config", default="llmswitchboard.example.yaml")
    trace_last.add_argument("--json", action="store_true")
    trace_last.add_argument("--content", action="store_true", help="print the latest input and output")
    trace_last.add_argument("--html", action="store_true", help="render the latest input and output as HTML")
    trace_last.add_argument("--env-file", default=".env")
    project = sub.add_parser("project", help="switch the W&B/Weave project new traces go to (no restart)")
    project.add_argument("name", nargs="?", help='e.g. "compiling LLM"; omit to show the current one')
    project.add_argument("--scope", choices=["global", "local"], default="global",
                         help="global: one user-level setting shared by every gateway; "
                              "local: this directory only, overrides global (default: global)")
    project.add_argument("--reset", action="store_true", help="clear the project chosen in --scope")
    project.add_argument("--config", default="llmswitchboard.example.yaml")
    project.add_argument("--url", help="instead of the shared file, call a running gateway, e.g. http://127.0.0.1:4001 "
                                       "(uses LLMSWITCHBOARD_API_KEY)")
    project.add_argument("--port", type=int, help="shortcut for --url http://127.0.0.1:PORT")
    project.add_argument("--env-file", default=".env")
    traces = sub.add_parser("traces", help="render calls stored in W&B Weave as HTML (request, response, cost)")
    traces.add_argument("--project", help="default: the active project, else the config's weave project")
    traces.add_argument("--url", help="ask the gateway running here which project it traces to, "
                                      "e.g. http://127.0.0.1:4002 (needs LLMSWITCHBOARD_API_KEY)")
    traces.add_argument("--port", type=int, help="shortcut for --url http://127.0.0.1:PORT")
    traces.add_argument("--entity")
    traces.add_argument("--limit", type=int, default=20)
    traces.add_argument("--search", "-q", help="only requests whose prompt/response/model contains these words")
    traces.add_argument("--model", help="only requests whose model name contains this")
    traces.add_argument("--profile", help="only requests served by this tray profile, e.g. llmswitchboard2")
    traces.add_argument("--status", help="only this status, e.g. succeeded or failed")
    traces.add_argument("--since", help="only newer than 30m / 2h / 7d, or an ISO date")
    traces.add_argument("--min-cost", type=float, help="only requests costing at least this many dollars")
    traces.add_argument("--scan", type=int, default=3000, help="recent calls to search through when filtering")
    traces.add_argument("--output", "-o", help="write HTML here instead of stdout")
    traces.add_argument("--config", default="llmswitchboard.example.yaml")
    traces.add_argument("--env-file", default=".env")
    args = parser.parse_args(argv)
    if args.command == "service":
        from llmswitchboard import service as svc

        base_dir = Path(args.base_dir or svc.remembered_config_dir() or ".").resolve()
        env_path = Path(args.env_file)
        env_path = env_path if env_path.is_absolute() else base_dir / env_path
        if os.name == "nt":  # one tray for the folder: every profile in it
            from llmswitchboard.tray import profile_files

            cmd = svc.tray_command(base_dir, args.env_file, args.search_port)
            if args.action == "print":
                print(svc.windows_command_line(cmd))
                return 0
            if args.action == "install":
                found = profile_files(base_dir)
                if not found:
                    print(f"error: no llmswitchboard*.yaml in {base_dir} (use --base-dir to point at the folder "
                          f"that holds your configs)", file=sys.stderr)
                    return 2
                try:
                    import PIL  # noqa: F401
                    import pystray  # noqa: F401
                except ImportError as exc:
                    print(f"error: install llmswitchboard[tray] for the tray icon ({exc})", file=sys.stderr)
                    return 2
                print("profiles: " + ", ".join(p.name for p in found))
            if args.action == "restart":
                return svc.manage("stop", cmd, base_dir) or svc.manage("start", cmd, base_dir)
            return svc.manage(args.action, cmd, base_dir)
        if args.port or args.host or args.config:
            print("note: --port, --host and --config are ignored; each llmswitchboard*.yaml in --base-dir is a "
                  "profile with its own server: {host, port}", file=sys.stderr)
        if args.action in {"install", "print"}:
            try:
                units = svc.linux_units(base_dir, env_path, args.search_port)
            except ValueError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
            if not units:
                print(f"error: no llmswitchboard*.yaml in {base_dir} (use --base-dir to point at the folder "
                      f"that holds your configs)", file=sys.stderr)
                return 2
            if args.action == "print":
                for name, (text, _) in units.items():
                    print(f"# {svc.unit_dir() / name}\n{text}")
                return 0
            if not env_path.is_file():
                print(f"note: {env_path} does not exist yet; put provider keys (and LLMSWITCHBOARD_API_KEY for "
                      f"other machines) there, then run: llmswitchboard service restart", file=sys.stderr)
        return svc.manage_linux(args.action, units if args.action == "install" else {})
    if args.command == "search":
        base = Path(args.base_dir).resolve()
        env_path = Path(args.env_file)
        load_env_file(env_path if env_path.is_absolute() else base / env_path)
        key = os.getenv("LLMSWITCHBOARD_API_KEY")
        if not key and args.host not in {"127.0.0.1", "localhost", "::1"}:
            parser.error(f"set LLMSWITCHBOARD_API_KEY: --host {args.host} accepts other machines")
        try:
            import uvicorn
            from llmswitchboard.search import create_search_app
        except ImportError as exc:
            parser.error(f"install llmswitchboard[server] ({exc})")
        if args.parent_pid:
            exit_with_parent(args.parent_pid)
        shown = "localhost" if args.host in {"0.0.0.0", "::"} else args.host
        print(f"trace search for {base}: http://{shown}:{args.port}/traces", file=sys.stderr)
        uvicorn.run(create_search_app(base, key), host=args.host, port=args.port)
        return 0
    if args.command == "run":
        from llmswitchboard.tray import run_foreground

        workdir = Path(args.base_dir).resolve()
        env_path = Path(args.env_file)
        env_path = env_path if env_path.is_absolute() else workdir / env_path
        load_env_file(env_path)  # every profile's `serve` inherits these (and also reads --env-file itself)
        return run_foreground(workdir, env_path, args.search_port, args.profile)
    if args.command == "tray":
        from llmswitchboard import service as svc
        from llmswitchboard.tray import run_tray

        workdir = Path(args.base_dir or svc.remembered_config_dir() or ".").resolve()
        env_path = Path(args.env_file)
        env_path = env_path if env_path.is_absolute() else workdir / env_path
        load_env_file(env_path)  # every profile's `serve` inherits these (and also reads --env-file itself)
        pid_file = svc.pid_path(workdir)
        pid_file.parent.mkdir(parents=True, exist_ok=True)
        pid_file.write_text(str(os.getpid()))
        try:
            return run_tray(workdir, env_path, args.search_port)
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        finally:
            try:
                if pid_file.read_text().strip() == str(os.getpid()):
                    pid_file.unlink()
            except OSError:
                pass
    load_env_file(getattr(args, "env_file", ".env"))

    if args.command in {"project", "traces"}:
        from llmswitchboard.config import load_config, project_files

        config = load_config(args.config) if args.config and Path(args.config).is_file() else {}
        trace_cfg = config.get("trace") or {}
        files = {scope: Path(path).expanduser() for scope, path in project_files(trace_cfg).items()}
        weave_cfg = trace_cfg.get("weave")
        weave_cfg = weave_cfg if isinstance(weave_cfg, dict) else {}

        def saved(scope: str) -> str | None:
            try:
                return json.loads(files[scope].read_text(encoding="utf-8"))["project"]
            except (OSError, ValueError, KeyError):
                return None

        def active_project() -> str | None:
            return saved("local") or saved("global")

        if args.command == "project":
            from llmswitchboard.tracing import normalize_project

            base = gateway_url(args.url, args.port)
            if base:
                body = None if args.name is None and not args.reset else {
                    "project": None if args.reset else args.name, "scope": args.scope}
                print(json.dumps(gateway_request(base, "/v1/admin/project", body)))
                return 0
            target = files[args.scope]
            if args.reset:
                target.unlink(missing_ok=True)
            elif args.name:
                try:
                    name = normalize_project(args.name)
                except ValueError as exc:
                    print(f"error: {exc}", file=sys.stderr)
                    return 2
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps({"project": name}), encoding="utf-8")
            print(active_project() or f"(config default: {weave_cfg.get('project', 'llmswitchboard')})")
            for scope in ("local", "global"):
                print(f"  {scope:<6} {saved(scope) or '-'}  ({files[scope]})", file=sys.stderr)
            return 0

        from llmswitchboard.traceview import fetch_calls, render

        base = gateway_url(args.url, args.port)
        if base:  # let the running gateway search its own traces (with its own W&B login)
            from urllib.parse import urlencode

            query = {"format": "html", "limit": args.limit, "scan": args.scan, "q": args.search,
                     "model": args.model, "profile": args.profile, "status": args.status, "since": args.since, "min_cost": args.min_cost}
            try:
                page = gateway_request(base, "/v1/admin/traces?" + urlencode(
                    {k: v for k, v in query.items() if v is not None}), raw=True)
            except OSError as exc:
                print(f"error: could not search the gateway at {base}: {exc}", file=sys.stderr)
                return 1
            if args.output:
                Path(args.output).write_text(page, encoding="utf-8")
                print(f"wrote {args.output}", file=sys.stderr)
            else:
                print(page)
            return 0
        name = args.project or active_project() or weave_cfg.get("project", "llmgateway")
        from llmswitchboard.traceview import matcher

        try:
            keep = matcher(args.search, args.model, args.status, args.since, args.min_cost, profile=args.profile)
        except ValueError as exc:
            print(f"error: bad --since: {exc}", file=sys.stderr)
            return 2
        rows = fetch_calls(name, args.entity or weave_cfg.get("entity"), args.limit, keep, args.scan)
        if keep:
            print(f"{len(rows)} matching request(s)", file=sys.stderr)
        page = render(name, rows)
        if args.output:
            Path(args.output).write_text(page, encoding="utf-8")
            print(f"wrote {args.output}", file=sys.stderr)
        else:
            print(page)
        return 0

    if args.command == "trace-last":
        from llmswitchboard.config import load_config
        from llmswitchboard.folders import state_folder

        config = load_config(args.config) if args.config else {}
        path = Path((config.get("trace") or {}).get("path") or state_folder() / "traces.jsonl").expanduser()
        if not path.is_file():
            print(f"trace file not found: {path}", file=sys.stderr)
            return 1
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not records:
            print(f"no traces in {path}", file=sys.stderr)
            return 1
        run_id = records[-1].get("run_id")
        latest = [record for record in records if record.get("run_id") == run_id]
        if args.html:
            record = latest[-1]
            input_text = html.escape(json.dumps(record.get("input"), indent=2, ensure_ascii=False))
            output_text = html.escape(str(record.get("output") or ""))
            print(f"<!doctype html><meta charset='utf-8'><title>llmswitchboard trace</title>"
                  f"<h1>Latest llmswitchboard trace</h1><h2>Input</h2><pre>{input_text}</pre>"
                  f"<h2>Output</h2><pre>{output_text}</pre>")
        elif args.content:
            record = latest[-1]
            print(json.dumps({"input": record.get("input"), "output": record.get("output")}, indent=2))
        elif args.json:
            print(json.dumps(latest, indent=2))
        else:
            print(json.dumps(latest[-1], indent=2))
        return 0

    if args.command == "serve":
        from llmswitchboard.config import build_client

        args.host, args.port = server_options(args.config, args.host, args.port)
        key = os.getenv("LLMSWITCHBOARD_API_KEY")
        if not key and args.host not in {"127.0.0.1", "localhost", "::1"}:
            parser.error(f"set LLMSWITCHBOARD_API_KEY: --host {args.host} accepts other machines "
                         "(callers on this machine need no key)")
        try:
            import uvicorn
            from llmswitchboard.responses import create_app
        except ImportError as exc:
            parser.error(f"install llmswitchboard[server] ({exc})")
        if args.parent_pid:
            exit_with_parent(args.parent_pid)
        client = build_client(args.config or {}, env_file=None, policy_file=args.policy_file)
        shown = "localhost" if args.host in {"0.0.0.0", "::"} else args.host
        print(f"gateway:      http://{shown}:{args.port}/v1\ntrace search: http://{shown}:{args.port}/traces",
              file=sys.stderr)
        profile = os.getenv("LLMSWITCHBOARD_PROFILE") or None  # set by the tray: tags every request
        uvicorn.run(create_app(client, args.model, key, profile=profile), host=args.host, port=args.port)
        return 0

    if args.command == "proxy":
        from llmswitchboard.proxy import run_proxy

        try:
            return run_proxy(args.host, args.port, args.config, write_only=args.write_config_only)
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    if args.command == "proxy-server":
        # Entry point used by the frozen executable because PyInstaller does not ship
        # the standalone `litellm` console-script wrapper.
        from litellm.proxy.proxy_cli import run_server

        forwarded = args.litellm_args
        if forwarded[:1] == ["--"]:
            forwarded = forwarded[1:]
        return int(run_server.main(args=forwarded, standalone_mode=False) or 0)

    policy = SelectionPolicy(
        providers=None if args.providers == "all" else tuple(p.strip() for p in args.providers.split(",")),
        require_credentials=not args.ignore_credentials,
        excluded_quantizations=frozenset() if args.allow_quantized else SelectionPolicy().excluded_quantizations,
        allowed_variants=frozenset(args.allow_variant),
        input_tokens=args.input_tokens,
        output_tokens=args.output_tokens,
    )
    if args.all:
        policy = replace(
            policy, providers=None, require_credentials=False,
            excluded_quantizations=frozenset(), allow_any_variant=True,
        )
    fetcher = JsonFetcher(ttl_seconds=0 if args.refresh else 24 * 3600)
    selector = RouteSelector(policy=policy, fetcher=fetcher)
    accepted, rejected = selector.candidates(args.model, regex=args.regex)
    groups: dict[str, list] = {}
    for item in accepted:  # accepted is already cheapest-first, so groups keep that order
        groups.setdefault(item.offer.quantization or "none/unknown", []).append(item)
    if args.group_by_quant:
        groups = {name: items[: args.limit] if args.limit else items for name, items in groups.items()}
        accepted = [item for items in groups.values() for item in items]
    elif args.limit:
        accepted = accepted[: args.limit]

    if args.json:
        print(json.dumps({
            "model": args.model,
            **({"groups": {n: [{**r.offer.to_dict(), "estimated_cost": r.estimated_cost} for r in i]
                           for n, i in groups.items()}} if args.group_by_quant else {}),
            "offers": [{**r.offer.to_dict(), "estimated_cost": r.estimated_cost} for r in accepted],
            "rejected": [{**o.to_dict(), "reason": why} for o, why in rejected] if args.show_rejected else [],
        }, indent=2))
        return 0 if accepted else 1

    def row(offer, cost: str, note: str = "") -> str:
        return (
            f"{cost:>12}  {offer.input_cost_per_token * 1e6:>8.3f}  {offer.output_cost_per_token * 1e6:>8.3f}"
            f"  {(offer.quantization or '-'):<8} {offer.route:<10} {offer.provider:<24} {offer.model_id} {note}"
        )

    print(f"{'est. $/call':>12}  {'in $/M':>8}  {'out $/M':>8}  {'quant':<8} {'route':<10} {'provider':<24} model")
    if args.group_by_quant:
        for name, items in groups.items():
            print(f"\n== quantization: {name} ({len(items)} shown, cheapest ${items[0].estimated_cost:.6f}/call)")
            for item in items:
                print(row(item.offer, f"{item.estimated_cost:.6f}"))
    else:
        for item in accepted:
            print(row(item.offer, f"{item.estimated_cost:.6f}"))
    if args.show_rejected:
        for offer, why in rejected:
            print(row(offer, "-", f"[{why}]"))
    if not accepted:
        print(f"\n{NoOfferError(args.model, rejected)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
