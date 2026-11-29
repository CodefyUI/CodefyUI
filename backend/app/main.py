import asyncio
import logging
import mimetypes
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse, urlsplit
from uuid import uuid4

# Windows reads MIME types from the registry, which other installers (VS, IIS,
# antivirus, etc.) routinely clobber — `.js` often ends up as `text/plain`,
# which browsers refuse to execute under `<script type="module">` strict MIME
# checks, leaving the SPA blank. Force the correct types in-process so we
# never depend on whatever the host registry happens to say.
if sys.platform == "win32":
    mimetypes.add_type("text/javascript", ".js")
    mimetypes.add_type("text/javascript", ".mjs")
    mimetypes.add_type("text/css", ".css")
    mimetypes.add_type("application/json", ".json")
    mimetypes.add_type("image/svg+xml", ".svg")
    mimetypes.add_type("font/woff2", ".woff2")
    mimetypes.add_type("font/woff", ".woff")

mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("application/json", ".json")
mimetypes.add_type("image/svg+xml", ".svg")
mimetypes.add_type("font/woff2", ".woff2")
mimetypes.add_type("font/woff", ".woff")

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.convertors import Convertor, register_url_convertor

from .api import (
    routes_agent_context,
    routes_agent_files,
    routes_apps,
    routes_custom_nodes,
    routes_examples,
    routes_data_files,
    routes_execution_outputs,
    routes_execution_state,
    routes_git,
    routes_graph,
    routes_graph_run,
    routes_images,
    routes_keys,
    routes_llm,
    routes_media,
    routes_models,
    routes_nodes,
    routes_packs,
    routes_plugin_frontend,
    routes_plugin_jobs,
    routes_plugins,
    routes_presets,
    routes_projects,
    routes_runs,
    routes_skills,
    routes_studies,
    routes_sweeps,
    routes_system,
    routes_workers,
    ws_execution,
    ws_worker,
)
from .config import settings
from .core.auth import (
    TOKEN_HEADER,
    allowed_hosts,
    constant_time_equals,
    host_is_allowed,
    init_allowed_hosts,
    local_interface_ips,
    session_token,
    write_token_file,
)
from .core.body_limit import BodySizeLimitMiddleware, RequestBodyTooLarge
from .core.cache import execution_cache_stats
from .core.coded_http import CodedHTTPException, coded_http_exception_handler
from .core.db import Database
from .core.git.service import GitService
from .core import instance_lock
from .core.logging_config import setup_logging
from .core.node_registry import node_catalog, registry
from .core.node_state_store import NodeStateStore
from .core.packs import restart as pack_restart
from .core.packs.service import PackService
from .core.port_stats import PortStatsCache
from .core.version import get_version
from .core import plugin_loader
from .core.plugin_loader import (
    discover_plugin_nodes,
    iter_plugin_dirs,
    load_lockfile,
)
from .core.plugins.reload import rediscover_now
from .core.plugins.service import PluginService
from .core.preset_registry import preset_registry
from .core.port_stats import worker_stats_key
from .core.run_output_store import MAX_RUNS as RUN_OUTPUT_STORE_MAX_RUNS, RunOutputStore
from .core.run_service import RunService
from .core.security_headers import install_outermost as install_security_headers
from .core.ssh_launch import SshLauncher
from .core.worker_store import WorkerStore
from .core.workers import WorkerRegistry
from .core.run_store import RunStore
from .core.study_coordinator import StudyCoordinator
from .core.study_store import StudyStore
from .core.sweep_store import SweepStore
from .core.transfer import UPLOAD_PATH_PATTERN
from .core.tunnel_listener import tunnel_of, worker_token_route

logger = logging.getLogger(__name__)

# Identifies THIS process, generated once at import. Reported by /api/health
# so the SPA can tell "the server is back" from "the server never went away":
# after a restart-mode pack install the frontend polls health, and a health
# that answers again is not proof a NEW process came up — only a boot_id it
# has not seen before is.
BOOT_ID = uuid4().hex


# Mutating methods that require a valid session token. GET/HEAD/OPTIONS are
# unauthenticated reads (the spa_fallback path-traversal fix elsewhere prevents
# those from leaking arbitrary files), so they only need the Host check.
_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

# Paths that intentionally skip auth: the bootstrap endpoint (frontend uses
# it to *get* the token), and Starlette's docs/openapi which are read-only
# anyway. The Host header check still applies.
_AUTH_EXEMPT_PATHS = frozenset({
    "/api/auth/bootstrap",
})

# (method, path) pairs that skip the session-token check, and nothing else
# at those paths. Worker enrollment (#780) is called by an agent on another
# machine, which holds an enrollment token and no session token; the route
# checks that token and rate-limits itself.
_AUTH_EXEMPT_ROUTES = frozenset({
    ("POST", routes_workers.ENROLL_PATH),
})

# The same, for a path with a run id in it: a worker uploads its run's
# outputs (#785) with its worker token, which the route checks itself
# (``routes_runs._uploader``: the session token, or the token of the worker
# the run is on). POST only; every other method at the path is guarded.
_AUTH_EXEMPT_ROUTE_PATTERNS = (
    ("POST", UPLOAD_PATH_PATTERN),
)

# Router prefixes whose routes carry their OWN route-level auth dependency
# (exactly one each — enforced by tests/test_auth_drift.py). auth_guard
# skips them entirely; host_guard still applies to everything.
_AUTH_EXEMPT_PREFIXES = ("/api/apps", "/api/keys")

#: The header a window sends with every write: the ``project_id`` of the
#: project it loaded (phase 4A, R3). See :func:`_project_mismatch`.
PROJECT_HEADER = "X-CodefyUI-Project"
#: Writes the project check leaves alone: switching itself, which a window
#: left on an old project may do (it reloads afterwards).
_PROJECT_CHECK_EXEMPT_PREFIXES = ("/api/projects",)


def _project_mismatch(request: Request) -> JSONResponse | None:
    """409 ``project_changed`` for a write from a window on another project.

    The one place this is checked, for every mutating ``/api/`` route
    (``test_every_write_route_checks_the_project`` enumerates them): a
    graph saved, a run submitted or a commit made from a window that still
    shows project A while B is open would otherwise land in B. A request
    without the header is accepted, so the CLI, scripts and API clients
    are unaffected.
    """
    if request.method not in _MUTATING_METHODS:
        return None
    path = request.url.path
    if not path.startswith("/api/") or any(
            path == p or path.startswith(p + "/")
            for p in _PROJECT_CHECK_EXEMPT_PREFIXES):
        return None
    sent = request.headers.get(PROJECT_HEADER)
    if sent is None:
        return None
    from .core.projects import project_id

    current = project_id(settings.PROJECT_DIR)
    if sent == current:
        return None
    return JSONResponse(status_code=409, content={"detail": {
        "code": "project_changed",
        "message": ("This window is on a project that is no longer open; "
                    "reload the page to continue in the open project"),
        "details": {"sent": sent, "current": current},
    }})


def _local_device_facts() -> list:
    """This process's devices with their CUDA UUIDs, for matching
    workers' cards to ours (#773, #842). Called once, off the event loop,
    when the first worker needs it (``WorkerRegistry.probe_local_devices``)."""
    from .core.resources import probe_devices

    return probe_devices()


def _prefix_exempt(path: str) -> bool:
    """Exact-or-slash prefix match: '/api/apps' and '/api/apps/x' are
    exempt, '/api/appsfoo' is not. Footgun (spec Section 8): a future
    bare route at an exempt prefix matches ``path == p`` and is ALSO
    exempt — the drift test, not this middleware, is the guarantee.
    """
    return any(
        path == prefix or path.startswith(prefix + "/")
        for prefix in _AUTH_EXEMPT_PREFIXES
    )


def _extra_allowed_host_entries() -> list[str]:
    """Extra Host-whitelist entries beyond the bind address.

    ``EXTRA_ALLOWED_HOSTS`` (comma-separated str — see config.py) split
    and stripped; plus, when binding a wildcard (which init_allowed_hosts
    deliberately skips), each concrete interface IP as ``{ip}:{port}``.
    """
    entries = [
        entry.strip()
        for entry in settings.EXTRA_ALLOWED_HOSTS.split(",")
        if entry.strip()
    ]
    if settings.HOST in ("0.0.0.0", "::"):
        entries.extend(
            f"{ip}:{settings.PORT}" for ip in local_interface_ips()
        )
    return entries


def _has_port(entry: str) -> bool:
    """True when a whitelist *entry* carries an explicit port —
    ``host:port`` or ``[ipv6]:port`` — i.e. it is directly usable as the
    authority of a printable URL.

    Structural on purpose. Both a naive ``":" in entry`` check and a
    parse-based one (``ipaddress.ip_address``) mis-classify IPv6 forms:
    the former keeps the portless ``"::1"``, and the latter only excluded
    ``"::1:8000"`` by accident — four-digit ports happen to parse as a
    hextet while five-digit ports (10000-65535) do not, so the malformed
    line came back on high ports. Bracket structure is unambiguous:
    bracketed entries have a port iff ``"]:"`` appears; unbracketed
    entries (hostname/IPv4 only — ``init_allowed_hosts`` never suffixes a
    port onto unbracketed IPv6) have a port iff they contain exactly one
    colon.
    """
    if entry.startswith("["):
        return "]:" in entry
    return entry.count(":") == 1


def _reachable_urls() -> list[str]:
    """Sorted ``http://host:port`` lines worth printing at startup: every
    whitelisted entry that carries a real port (spec Section 9's startup
    transparency log)."""
    return sorted(
        f"http://{h}" for h in allowed_hosts() if _has_port(h)
    )


def _installer_job_id(
        installer: PackService | PluginService | None) -> str | None:
    """The id of the install *installer* is running now, or None.

    What each of the two package installers is handed as its
    ``busy_elsewhere``: they write into the same site-packages under the same
    constraints freeze, so the one-job-at-a-time rule has to span both of
    them. Read through ``app.state`` at CALL time rather than captured at
    construction, because each service wants the OTHER -- one of the two
    cannot exist yet when the first one is built -- and ``getattr`` with a
    default because a service is cleared on the way down while the other may
    still be unwinding.
    """
    return None if installer is None else installer.current_job_id()


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging(
        level=settings.LOG_LEVEL,
        log_dir=settings.LOG_DIR,
        json_format=settings.LOG_JSON,
    )
    # One server per data store, settled before anything below writes.
    # uvicorn runs this BEFORE it binds the port, so a second start used to
    # replace the live server's session.token and mark its runs interrupted
    # in the shared database, and only then fail to bind. A refused start
    # raises here -- uvicorn logs "Application startup failed" and exits
    # non-zero -- and a held lock is let go after the body's own shutdown,
    # or after a startup that fails part-way. See core/instance_lock.py.
    with instance_lock.hold(instance_lock.server_locks(),
                            host=settings.HOST, port=settings.PORT):
        async with _lifespan_body(app):
            yield


@asynccontextmanager
async def _lifespan_body(app: FastAPI):
    """Everything the server starts and stops, under the instance lock."""
    # Which project to open (phase 4A): --project, an explicit
    # CODEFYUI_GRAPHS_DIR, the last open project, old flat graphs, or the
    # default project. Opening it re-derives the data roots and loads its
    # .env (execution-time secrets only, an already-set variable wins,
    # trusted contents only), all before node/plugin discovery.
    # CODEFYUI_* config keys in a .env are IGNORED -- spec 7.3.
    from .core import projects as _projects
    _projects.resolve_startup_project()
    if _projects.current_env.applied:
        # Log the COUNT only, never the values.
        logger.info("Loaded %d value(s) from project .env", len(_projects.current_env.applied))

    # Populate Host whitelist and persist the session token before any handler
    # can fire. Frontend bootstrap reads the token via /api/auth/bootstrap; CLI
    # tools (e.g. `cdui plugin install` → POST /api/plugins/reload) read it
    # from the file.
    init_allowed_hosts(settings.HOST, settings.PORT, extra=[
        urlparse(o).netloc for o in settings.CORS_ORIGINS
    ] + _extra_allowed_host_entries())
    if settings.HOST not in ("127.0.0.1", "localhost", "::1"):
        # Startup transparency for non-loopback binds (spec Section 9):
        # print the effective whitelist and the reachable URLs. Anyone who
        # can reach the port controls the instance — the docs carry the
        # full framing; this log makes the exposure visible at start.
        logger.warning(
            "Serving on a non-loopback bind (%s:%s) — anyone who can "
            "reach this port controls the instance; use only on trusted "
            "networks.",
            settings.HOST, settings.PORT,
        )
        logger.info("Host whitelist: %s", ", ".join(sorted(allowed_hosts())))
        logger.info("Reachable at: %s", ", ".join(_reachable_urls()))
    token_path = write_token_file()
    logger.info("Session token written to %s", token_path)

    # Discover built-in nodes
    count = registry.discover(settings.NODES_DIR, "app.nodes")
    logger.info("Discovered %d built-in nodes", count)

    # Discover custom nodes
    custom_count = registry.discover(settings.CUSTOM_NODES_DIR, "app.custom_nodes")
    logger.info("Discovered %d custom nodes", custom_count)

    # Discover plugin nodes (per-user installed packs + built-in direction packs)
    lockfile = load_lockfile()
    plugin_count, pack_count = discover_plugin_nodes(
        registry,
        plugin_loader.plugins_builtin_root(),
        plugin_loader.plugins_user_root(),
        lockfile,
    )
    logger.info(
        "Discovered %d plugin nodes from %d active plugin(s)", plugin_count, pack_count
    )

    for name in sorted(registry.nodes.keys()):
        logger.debug("  - %s (%s)", name, registry.nodes[name].CATEGORY)

    # Discover presets (built-in, then exported from the editor, #600, then
    # per-plugin)
    preset_count = preset_registry.discover(settings.PRESETS_DIR, registry)
    preset_count += preset_registry.discover(settings.USER_PRESETS_DIR, registry)
    for _plugin_id, plugin_dir in iter_plugin_dirs(
        plugin_loader.plugins_builtin_root(), plugin_loader.plugins_user_root(), lockfile
    ):
        preset_count += preset_registry.discover(plugin_dir / "presets", registry)
    logger.info("Discovered %d presets", preset_count)

    # The project's own mods/ (phase 4C): only when trusted; the gate is in
    # core/mods.py and is the one every reload and switch goes through.
    from .core import mods as project_mods

    project_mods.set_server_process()
    mods_status = project_mods.load_project_mods(settings.PROJECT_DIR)
    if settings.PROJECT_DIR is not None and mods_status["state"] != "none":
        logger.info("Project mods: %s, %d node(s) loaded", mods_status["state"],
                    len(mods_status["nodes"]))
    for name in sorted(preset_registry.presets.keys()):
        logger.debug("  * %s", name)

    # ── Project transparency (spec 7.4) ────────────────────────────────
    if settings.PROJECT_DIR is not None:
        from .core.project import (
            check_pin_issues,
            git_provenance,
            read_project_manifest,
        )
        commit, dirty = git_provenance(settings.PROJECT_DIR)
        if commit is None:
            # A project made by create / the default project has a
            # repository but no commit yet: say so rather than "not a repo".
            unborn = (Path(settings.PROJECT_DIR) / ".git").exists()
            logger.info("Project: %s (%s)", settings.PROJECT_DIR,
                        "git, no commits yet" if unborn else "not a repo")
        else:
            logger.info("Project: %s (git %s%s)", settings.PROJECT_DIR,
                        commit[:7], " dirty" if dirty else "")
        # Shared stale-pin rule (issue #85): same classification the CLI's
        # `cdui project validate` consumes.
        issues = check_pin_issues(
            read_project_manifest(settings.PROJECT_DIR), lockfile)
        stale = sorted(i.plugin_id for i in issues if i.kind != "malformed")
        malformed = sorted(i.plugin_id for i in issues if i.kind == "malformed")
        if stale:
            # ONE warning; no auto-install at startup (spec 7.4).
            logger.warning(
                "Project plugin pins missing/mismatched: %s -- run "
                "`cdui project restore`", ", ".join(stale))
        if malformed:
            # Warn-and-skip: a non-table pin cannot be enforced or restored.
            logger.warning(
                "Project manifest has malformed plugin pins (skipped): %s -- "
                "each pin must be a table like "
                "{ url = \"...\", ref = \"...\", sha = \"...\" }",
                ", ".join(malformed))

    # In-memory store for captured per-run node outputs (Teaching Inspector).
    # Bounded by runs AND by bytes (#135) — twenty runs of MNIST batches and
    # twenty runs of 4K feature maps are three orders of magnitude apart.
    app.state.run_output_store = RunOutputStore(
        max_runs=RUN_OUTPUT_STORE_MAX_RUNS,
        max_bytes=settings.RUN_OUTPUT_STORE_MAX_MB * 1024 * 1024,
    )

    # Memoised /stats payloads for those captures (#129). Bounded by BYTES —
    # a stat payload ranges from ~1.5 KB to ~50 KB, so an entry count would
    # be a limit in name only.
    app.state.port_stats_cache = PortStatsCache(
        max_bytes=settings.STATS_CACHE_MAX_BYTES
    )

    # Persistent ``nn.Module`` instances per (graph, node, structure-hash).
    # Lifetime: server process. Survives Run clicks; lost on restart.
    app.state.node_state_store = NodeStateStore(
        max_modules=200,
        max_bytes=settings.NODE_STATE_STORE_MAX_MB * 1024 * 1024,
    )

    # ── Stage-2 storage: published apps, API keys, run records ─────────
    # Routes access it via getattr(app.state, "db", None) and 503 when
    # absent (routes_execution_outputs precedent) — the lifespan does not
    # run under httpx ASGITransport, so tests set app.state.db directly.
    db = Database(settings.DB_PATH)
    await asyncio.to_thread(db.connect)
    app.state.db = db
    logger.info("SQLite storage ready at %s", settings.DB_PATH)
    # Startup retention prune (no-op at the default RUNS_RETENTION_DAYS=0;
    # prune_runs itself logs loudly when it deletes anything).
    await db.prune_runs(settings.RUNS_RETENTION_DAYS, force=True)
    # Per-slug invoke serialization (spec Decision I); entries are pruned
    # on app delete.
    app.state.app_locks = {}

    # ── Run Service (#120): server-owned graph runs ────────────────────
    # Owns its own asyncio.Tasks, so it must be created after the DB and
    # drained before it closes (see the shutdown block below).
    # The per-event payload cap is NOT passed: RunService reads
    # settings.RUN_EVENT_PAYLOAD_CAP_BYTES itself, so there is one place the
    # ceiling comes from rather than a lifespan-only override that leaves
    # every other construction of the service on a different number.
    # Worker agents (#772) register here when they connect to /ws/worker.
    # With none connected, the run service behaves exactly as without it:
    # a run without a target is placed and executed in this process.
    worker_registry = WorkerRegistry(
        local_devices=_local_device_facts, probe_off_loop=True,
        resume_grace_s=settings.WORKER_RESUME_GRACE_S,
        node_catalog=node_catalog,
        output_fetch_timeout_s=settings.WORKER_OUTPUT_FETCH_TIMEOUT_S)
    app.state.worker_registry = worker_registry
    # A worker run's recorded outputs stay on its worker (#789); this
    # store retains them by run id, and evicting one tells the worker.
    app.state.run_output_store.on_remote_drop = worker_registry.outputs.drop
    # Its stats, cached once the run ended there, go when the run does.
    _stats_cache = app.state.port_stats_cache
    app.state.run_output_store.on_remote_forget = (
        lambda run_id: _stats_cache.drop_prefix(
            worker_stats_key(run_id, None, None)[:2]))
    # Enrolled workers (#780) are known before they dial in, as offline, so
    # a run can target one and wait. None enrolled: nothing changes.
    worker_store = WorkerStore(db)
    app.state.worker_store = worker_store
    worker_registry.load_known(await worker_store.list_workers())
    # How each worker card admits runs (#788); no row: exclusive.
    worker_registry.load_policies(await worker_store.list_device_policies())
    run_service = RunService(
        RunStore(db),
        output_store=app.state.run_output_store,
        retention_keep_last=settings.RUN_RETENTION_KEEP_LAST,
        workers=worker_registry,
    )
    app.state.run_service = run_service
    # Sweeps (#140) read and write their own table through the same
    # Database. Built here, next to the run service, only so the routes can
    # 503 honestly when it is absent -- the lifespan does not run under
    # httpx's ASGITransport, and tests set app.state directly.
    app.state.sweep_store = SweepStore(db)
    # Order matters. Recovery FIRST: nothing resumes a `running` row after a
    # restart, and retention never deletes an active run — so an abandoned
    # one would keep its events and metrics forever. Retiring it is what
    # makes it prunable in the very next call. Both steps log their own
    # counts when they do anything.
    await run_service.recover_interrupted()
    # Studies (#343) next: their children were just retired as interrupted,
    # so each study still marked active is reconciled and settled
    # (interrupted, waiting for an explicit resume, unless its
    # resume_policy is auto). BEFORE the first prune, so every child's
    # evidence is on its attempt row before retention can delete the run.
    study_coordinator = StudyCoordinator(run_service, StudyStore(db))
    app.state.study_coordinator = study_coordinator
    await study_coordinator.recover()
    # Then the SECRET sweep (#251): recovery has just made every row terminal,
    # which is the only kind this may rewrite, and pruning has not yet run —
    # so a row that is about to be deleted costs one wasted scrub rather than
    # a key surviving in a row that pruning was never going to reach.
    await run_service.scrub_stored_secrets()
    await run_service.prune_retention()
    # Uploads a worker was sending when an earlier server died (#785):
    # their `.incoming-*` temporary files would stay forever. Reads the
    # upload ledger only; no walk of the data folders.
    from .core.transfer import sweep_incoming
    try:
        await asyncio.to_thread(sweep_incoming)
    except Exception:  # noqa: BLE001 -- housekeeping must not block startup
        logger.warning("could not sweep unfinished uploads", exc_info=True)
    # The S3 artifact backend (#791) asked for but unusable: say why once,
    # here, rather than only as worker runs quietly use the transfer backend.
    from .core import s3 as s3_backend
    s3_problem = s3_backend.problem()
    if s3_problem is not None:
        logger.warning("CODEFYUI_S3_ENABLED is set, but the S3 artifact "
                       "backend is off: %s", s3_problem)
    elif s3_backend.enabled():
        logger.info("S3 artifact backend on: bucket %s%s (credentials: %s)",
                    settings.S3_BUCKET,
                    f" at {settings.S3_ENDPOINT_URL}"
                    if settings.S3_ENDPOINT_URL else "",
                    settings.S3_CREDENTIALS)

    # ── Package Center: one optional-pack install at a time ────────────
    # Same lifetime rules as the run service above: it owns an asyncio.Task
    # and a worker thread, so it is drained in the shutdown block below.
    #
    # A pending restart file still on disk at startup is the wreckage of a
    # restart-mode install that did not happen -- the process that claimed it
    # is gone -- and leaving it there would refuse every future one with "an
    # install is already pending". A claim whose process is still alive is
    # left exactly where it is: that is another server, mid-handshake.
    if pack_restart.clear_stale_pending():
        logger.info("Cleared a stale pending restart file (the install it "
                    "claimed never ran)")
    # `runs_active` is the veto on ending this process for an install: a
    # graph run dies with the server, and that is minutes or hours of
    # somebody's training thrown away. Passed as a closure so the service
    # asks the question without holding the application.
    #
    # `busy_elsewhere` is the same shape of question asked of the OTHER
    # installer. The two are built one after the other and wired through
    # `app.state`, because each wants the one that does not exist yet when
    # it is constructed.
    pack_service = PackService(
        runs_active=lambda: pack_restart.runs_active(app),
        busy_elsewhere=lambda: _installer_job_id(
            getattr(app.state, "plugin_service", None)))
    app.state.pack_service = pack_service

    # ── Plugin Center: one plugin install at a time ────────────────────
    # The same lifetime rules, and the same interpreter: a plugin install
    # runs `uv pip install` into the site-packages the Package Center is
    # installing into, so the two refuse each other rather than corrupting
    # one environment between them.
    plugin_service = PluginService(
        busy_elsewhere=lambda: _installer_job_id(
            getattr(app.state, "pack_service", None)))
    app.state.plugin_service = plugin_service

    # ── Source Control: the host's own git, in the open project ────────
    # Nothing to start and nothing to drain -- it owns no task and no
    # thread of its own, only a lock and the project directory, which it
    # reads through a closure rather than at startup: `--project` can be
    # set after this process has booted, and a service holding the value
    # from now would keep pointing at wherever it was then.
    app.state.git_service = GitService(
        project_dir=lambda: settings.PROJECT_DIR)

    # ── SSH workers (#784): the ones this server starts itself ────────
    # Each enabled ``ssh_workers`` row gets its ``ssh -R`` process back.
    # None configured (the default): nothing is started, no port is held.
    ssh_launcher = SshLauncher(worker_store, worker_registry, app=app)
    app.state.ssh_launcher = ssh_launcher
    await ssh_launcher.start_all()

    yield

    # An install in flight when the server stops is cancelled and waited for
    # (bounded), so a pip subprocess is not left writing into site-packages
    # after the process that started it has gone.
    #
    # The plugin install goes FIRST because it borrows the Package Center's
    # machinery to install its dependencies -- the constraints freeze and the
    # uv runner -- and stopping the lender while the borrower is still
    # unwinding is the one order that could matter.
    await plugin_service.shutdown()
    app.state.plugin_service = None
    await pack_service.shutdown()
    app.state.pack_service = None
    app.state.git_service = None

    # Studies stop scheduling first, so a child the run service retires
    # below is recorded, not replaced by a new submission into a closing
    # queue (#343). The next boot settles them as interrupted.
    await study_coordinator.shutdown()
    app.state.study_coordinator = None
    # Drain in-flight runs BEFORE the handle goes away. Their tasks are the
    # only database work in the process that nobody is awaiting, and
    # `Database.close` would otherwise race a run's final writes (#119).
    # The run service retires its queue first and then dispatches nothing,
    # so no new run goes to a worker that is stopping.
    #
    # The SSH workers' sessions (#784) end at the same time, not before:
    # ``stop`` on each ssh's stdin stops its remote agent at once, and its
    # runs report how they ended while the run service is still here to
    # record them (bounded by ``ssh_launch.SHUTDOWN_GRACE_S``; a run that
    # did not report ends ``interrupted``, ``WorkerRegistry.stopped``).
    # The local drain never waits behind that teardown. Under ``cdui
    # stop``, which kills the server after about 2 s, the SSH runs' last
    # reports are best effort: the next start marks them ``interrupted``.
    await asyncio.gather(run_service.shutdown(), ssh_launcher.shutdown())
    app.state.ssh_launcher = None
    app.state.run_service = None
    # After the runs: a worker run's stop travels over its worker's socket.
    await worker_registry.shutdown()
    app.state.worker_registry = None
    app.state.worker_store = None

    # Release the SQLite handle so `cdui stop` on Windows frees the DB and
    # its WAL sidecar files (spec Section 13, Windows file locking).
    db.close()
    app.state.db = None


app = FastAPI(title=settings.APP_NAME, version=get_version(), lifespan=lifespan)


# ── Security middleware ───────────────────────────────────────────────
#
# Order matters: Starlette applies the *last-added* middleware *first*. We
# want the request to flow as:
#
#   incoming → host_guard → auth_guard → body_limit → CORS → route handler
#
# Because middleware adds in reverse order, we add CORS first (innermost),
# the body cap second, auth third, host fourth (outermost).

# Innermost: CORS preflight + response headers.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Content-Type", TOKEN_HEADER, "Authorization",
                   PROJECT_HEADER],
    expose_headers=[],
)

# Request-body ceiling, counted as the bytes arrive (core#265, core#242).
#
# DO NOT MOVE THIS OUTSIDE THE TWO GUARDS BELOW. The position is not a matter
# of taste and not merely about precedence — the cap stops working. Measured,
# by relocating it and running the suite: 17 tests fail and an over-limit
# request answers 400 "There was an error parsing the body" instead of 413.
#
# The reason is that auth_guard and host_guard are BaseHTTPMiddleware, which
# runs the downstream app in a task group and pumps `receive` through its own
# wrapper. An exception raised from an UPSTREAM `receive` does not survive that
# plumbing as itself; it surfaces to FastAPI's body parser as a generic
# failure, and FastAPI's `except Exception` rewrites it to a 400. Registered
# here, the cap's `receive` is the one the route reads from directly, so
# RequestBodyTooLarge reaches ExceptionMiddleware intact.
#
# Being inside the guards is also the behaviour we want on its own terms. An
# oversized request with a bad Host still answers 421 and one with no session
# token still answers 403, because both refuse without ever reading the body —
# and a body nobody reads is never counted. A size failure never masks an auth
# failure, and an unauthenticated caller is never handed a 413 that tells it
# the route exists.
#
# INSIDE CORS, finally: the 413 is rendered by ExceptionMiddleware (innermost
# of all), so it travels back out through CORSMiddleware and picks up the
# Access-Control-Allow-Origin header a cross-origin caller needs in order to
# read the status at all.
app.add_middleware(BodySizeLimitMiddleware)


@app.middleware("http")
async def auth_guard(request: Request, call_next):
    """Require the session token for any mutating request under /api/.

    GET requests are allowed through (the static-file routes and read-only
    endpoints don't change anything on disk), with the explicit exemption
    that the bootstrap endpoint is also unauthenticated — that's where the
    frontend obtains the token in the first place.
    """
    mismatch = _project_mismatch(request)
    if mismatch is not None:
        return mismatch
    path = request.url.path
    if path in _AUTH_EXEMPT_PATHS \
            or (request.method, path) in _AUTH_EXEMPT_ROUTES \
            or any(request.method == method and pattern.fullmatch(path)
                   for method, pattern in _AUTH_EXEMPT_ROUTE_PATTERNS):
        return await call_next(request)
    if _prefix_exempt(path):
        # /api/apps + /api/keys routes each declare exactly one explicit
        # auth dependency (require_session_token / require_api_key /
        # require_api_key_or_session) — enforced by the drift test.
        return await call_next(request)
    if request.method not in _MUTATING_METHODS:
        return await call_next(request)
    if not path.startswith("/api/"):
        # WebSocket upgrades and static-file mounts handle their own auth.
        return await call_next(request)

    provided = request.headers.get(TOKEN_HEADER)
    if not constant_time_equals(provided, session_token()):
        return JSONResponse(
            status_code=403,
            content={"detail": f"Missing or invalid {TOKEN_HEADER} header"},
        )
    return await call_next(request)


@app.middleware("http")
async def host_guard(request: Request, call_next):
    """Reject requests whose ``Host`` header isn't in our whitelist.

    This is the layer that closes DNS-rebinding attacks: a browser tricked
    into resolving ``attacker.com`` to ``127.0.0.1`` still sends
    ``Host: attacker.com`` (the browser doesn't know about the rebinding).
    """
    host = request.headers.get("host", "")
    path = request.url.path
    tunnel = tunnel_of(request.scope)
    if tunnel is not None:
        # An SSH worker's own listener (#784), never this server's port:
        # ``TunnelApp`` let only the agent routes through (its allow-list
        # is the one place they are named) and set this mark. The ``Host``
        # is whatever the far end of the forward sent, so it decides
        # nothing here.
        if worker_token_route(request.method, path):
            # The transfer backend (#785): only with a worker token, never
            # as the open read it is on the main port.
            store = getattr(request.app.state, "worker_store", None)
            provided = request.headers.get(TOKEN_HEADER)
            if store is None or not provided \
                    or await store.authenticate(provided) is None:
                logger.warning("refused %s %s through SSH worker %s's "
                               "tunnel without a worker token",
                               request.method, path, tunnel)
                return JSONResponse(
                    status_code=403,
                    content={"detail": "a worker token is required through "
                                       "an SSH tunnel"})
        return await call_next(request)
    if host_is_allowed(host):
        return await call_next(request)
    logger.warning("rejected request with Host=%r path=%s", host, path)
    return JSONResponse(
        status_code=421,
        content={"detail": "Misdirected Request (Host not allowed)"},
    )


# Outermost of all, outside Starlette's own ServerErrorMiddleware too:
# anti-clickjacking / nosniff / referrer headers on every response, the 421
# and 403 refusals above and an unhandled exception's 500 included.
install_security_headers(app)


# A refusal with a code beside its English detail (``core.coded_http``).
app.add_exception_handler(CodedHTTPException, coded_http_exception_handler)


@app.exception_handler(RequestBodyTooLarge)
async def body_too_large(request: Request, exc: RequestBodyTooLarge):
    """Render the body cap's 413 in the shape the calling route promises.

    One mechanism counts the bytes; this is the one place that decides how the
    refusal *reads*. Two routes answer with the 9-key run envelope on every
    single response, and that is not a local style choice — the per-app
    OpenAPI document served at ``GET /api/apps/{slug}/openapi.json`` types its
    ``default`` response as ``RunEnvelope``, so third-party clients generated
    from it decode a 413 as an envelope. Everything else in the API answers
    ``{"detail": ...}``, which is what the previous ``POST /api/runs`` cap
    returned and what FastAPI returns for every other HTTPException.

    Reached via Starlette's ``ExceptionMiddleware``: ``RequestBodyTooLarge``
    is an ``HTTPException`` subclass, and handler lookup walks the MRO, so
    this wins over the default HTTPException handler without displacing it
    for any other status.
    """
    params = request.path_params
    path = request.url.path
    if path.startswith("/api/graph/run/"):
        return routes_graph_run.error_response(
            413,
            run_id=uuid4().hex,
            graph=params.get("name", ""),
            code="payload_too_large",
            message=exc.detail,
        )
    if path.startswith("/api/apps/") and path.endswith("/invoke"):
        # version stays None: the cap fires before any version is resolved.
        slug = params.get("slug", "")
        return routes_graph_run.error_response(
            413,
            run_id=uuid4().hex,
            graph=slug,
            app=slug,
            code="payload_too_large",
            message=exc.detail,
        )
    return JSONResponse(status_code=413, content={"detail": exc.detail})


# ── Routers ────────────────────────────────────────────────────────────
app.include_router(routes_nodes.router)
app.include_router(routes_examples.router)
app.include_router(routes_graph.router)
app.include_router(routes_graph_run.router)
app.include_router(routes_presets.router)
app.include_router(routes_projects.router)
app.include_router(routes_custom_nodes.router)
app.include_router(routes_plugins.router)
app.include_router(routes_plugin_frontend.router)
app.include_router(routes_plugin_jobs.router)
app.include_router(routes_models.router)
app.include_router(routes_images.router)
app.include_router(routes_media.router)
app.include_router(routes_data_files.router)
app.include_router(routes_execution_outputs.router)
app.include_router(routes_execution_state.router)
app.include_router(routes_runs.router)
app.include_router(routes_workers.router)
app.include_router(routes_sweeps.router)
app.include_router(routes_studies.router)
app.include_router(routes_packs.router)
app.include_router(routes_git.router)
app.include_router(routes_system.router)
app.include_router(routes_llm.router)
app.include_router(routes_skills.router)
app.include_router(routes_agent_context.router)
app.include_router(routes_agent_files.router)
app.include_router(routes_apps.router)
app.include_router(routes_keys.router)
app.include_router(ws_execution.router)
app.include_router(ws_worker.router)


async def _cache_usage() -> dict[str, dict[str, int]]:
    """What the three in-memory stores are holding right now (#135).

    Additive on /api/health because "is the server about to run out of
    memory" is a health question, and until this existed the only way to
    answer it was to attach a profiler. Each block reports current bytes
    against the configured budget, plus the count-based limit that still
    applies alongside it.

    Every store is optional here: the lifespan does not run under httpx's
    ASGITransport, so a test client reaches this endpoint with nothing on
    ``app.state``. A missing store is omitted rather than reported as zero,
    which would read as "empty" instead of "not running".
    """
    usage: dict[str, dict[str, int]] = {
        "execution_cache": execution_cache_stats(),
    }
    output_store = getattr(app.state, "run_output_store", None)
    if output_store is not None:
        usage["run_output_store"] = await output_store.stats()
    state_store = getattr(app.state, "node_state_store", None)
    if state_store is not None:
        usage["node_state_store"] = state_store.stats()
    return usage


@app.get("/api/health")
async def health():
    body = {
        "status": "ok",
        # Unconditional, unlike `project` below: this is a new capability
        # rather than a refactor, and the whole point is that a bug reporter
        # on any install can state their version. It is also the first thing
        # `cdui status` and the install check can assert against.
        "version": get_version(),
        # Which PROCESS answered. A client watching for a restart cannot tell
        # "the server came back" from "it never went down" by whether this
        # route answers; a changed boot_id is the only proof.
        "boot_id": BOOT_ID,
        "nodes_loaded": len(registry.nodes),
        "presets_loaded": len(preset_registry.presets),
        "caches": await _cache_usage(),
    }
    if settings.PROJECT_DIR is not None:
        # Additive (spec ID4), project mode ONLY: the refactor guard requires
        # non-project responses to stay byte-for-byte identical, so this key
        # is omitted entirely (not even null) when PROJECT_DIR is unset.
        # The frontend (Tasks 12/13) and the Task 15 publish CLI's mismatch
        # refusal both read this to detect project mode + identity.
        body["project"] = str(settings.PROJECT_DIR)
    return body


def _bootstrap_is_cross_origin(request: Request) -> bool:
    """Did a page on ANOTHER origin ask for the token?

    The Host check stops DNS rebinding but not a page on a sibling origin
    that CORS lets read responses: the default ``CORS_ORIGINS`` lists
    ``localhost:3000/5173/5174`` for the Vite dev server, so any page on one
    of those ports could ``fetch()`` the token and then drive every write.
    The SPA calls this endpoint with a relative URL only, so same-origin is
    the whole legitimate audience. ``Sec-Fetch-Site`` (sent by every current
    browser, and passed through by the Vite proxy) decides; ``same-site`` is
    refused because ports do not count toward a site. A browser that sends no
    fetch metadata is judged by ``Origin`` against ``Host``; a request with
    neither (curl, the CLI, tests) is not a browser and is served.
    """
    site = request.headers.get("sec-fetch-site")
    if site is not None:
        return site.strip().lower() not in ("same-origin", "none")
    origin = request.headers.get("origin")
    if origin is None:
        return False
    # The whole origin -- scheme, host and port -- not the host alone: an
    # https page is another origin than the http server on the same
    # host:port. A malformed Origin (``http://[``) is refused, never a 500.
    try:
        parts = urlsplit(origin.strip())
    except ValueError:
        return True
    if parts.path or parts.query or parts.fragment or parts.username \
            or parts.password:
        return True
    theirs = _origin_key(parts.scheme.lower(), parts.netloc)
    ours = _origin_key(request.url.scheme.lower(),
                       request.headers.get("host", "").strip())
    return theirs is None or theirs != ours


_DEFAULT_PORTS = {"http": 80, "https": 443}


def _origin_key(scheme: str, netloc: str) -> tuple[str, str, int] | None:
    """``(scheme, host, port)`` with the scheme's default port filled in,
    or None when *netloc* is not a host[:port] of an http(s) origin."""
    if scheme not in _DEFAULT_PORTS or not netloc:
        return None
    try:
        parts = urlsplit(f"{scheme}://{netloc}")
        port = parts.port
    except ValueError:
        return None
    if not parts.hostname or parts.username or parts.password \
            or parts.path or parts.query or parts.fragment:
        return None
    return scheme, parts.hostname.lower(), port or _DEFAULT_PORTS[scheme]


@app.get("/api/auth/bootstrap")
async def auth_bootstrap(request: Request):
    """Hand the session token to the frontend.

    Reachable only when the Host header is whitelisted (the ``host_guard``
    middleware above rejects everything else), which stops DNS rebinding, and
    only to a same-origin caller (:func:`_bootstrap_is_cross_origin`), which
    stops a page on a CORS-allowed sibling origin. ``no-store`` keeps the
    token out of every cache.
    """
    no_store = {"Cache-Control": "no-store"}
    if _bootstrap_is_cross_origin(request):
        logger.warning("refused cross-origin session bootstrap from "
                       "Origin=%r Sec-Fetch-Site=%r",
                       request.headers.get("origin"),
                       request.headers.get("sec-fetch-site"))
        return JSONResponse(
            status_code=403, headers=no_store,
            content={"detail": "the session token is only served to "
                               "same-origin requests"})
    return JSONResponse({"token": session_token()}, headers=no_store)


@app.post("/api/nodes/reload")
async def reload_nodes():
    # Built-ins are immutable for the server lifetime — no point in paying
    # the reload tax. Custom nodes and plugins, however, may have been
    # edited on disk since the last load, so the re-discovery force-reloads
    # them to pick up the changes. Plugin presets are also re-scanned.
    return rediscover_now()


# Production mode: serve the pre-built frontend bundle. Skipped silently in
# dev when dist/ doesn't exist.
DIST_DIR = Path(__file__).resolve().parents[2] / "frontend" / "dist"

#: URL prefixes the SPA must never answer, so a frontend ``fetch()`` error
#: stays distinguishable from "the SPA loaded". Both halves of the exclusion
#: below are generated from this tuple, so they cannot drift apart.
NON_SPA_PREFIXES = ("api/", "ws/")


class _SpaPathConvertor(Convertor[str]):
    """``{full_path:spa_path}`` — everything ``:path`` matches, minus the API.

    #285. The catch-all used to be a plain ``{full_path:path}`` whose handler
    opened with a ``startswith`` check, on the reasoning that FastAPI matches
    in registration order and the catch-all is registered last. Registration
    order is not enough, because Starlette's router does not stop at the
    first route whose PATH matches — it records a path-matched/method-missed
    route as a PARTIAL match and keeps looking, and a partial match with no
    full match anywhere is answered **405 Method Not Allowed**.

    So ``DELETE /api/files/../../etc/passwd`` — no API route matches, because
    ``{filename}`` does not span ``/`` — reached this GET-only catch-all,
    matched it by path, missed it by method, and came back 405 instead of the
    404 that same request gets when ``dist/`` is absent. The handler's own
    check never ran: the 405 is produced by the router, before any handler.

    Excluding the prefixes in the PATTERN removes the route from
    consideration entirely, so an unhandled ``/api`` path is answered by the
    API layer in both builds — 404 when nothing matches, and still 405 when a
    real API route matched the path but not the method. That last case is the
    reason this is a lookahead in the catch-all rather than an all-methods
    ``/api/{rest:path}`` 404 route registered ahead of it: such a route would
    FULL-match every wrong-method request to a real endpoint and turn its
    honest 405 into a 404.
    """

    regex = "(?!" + "|".join(re.escape(prefix) for prefix in NON_SPA_PREFIXES) + ").*"

    def convert(self, value: str) -> str:
        return value

    def to_string(self, value: str) -> str:
        return value


register_url_convertor("spa_path", _SpaPathConvertor())


def mount_spa(target: FastAPI, dist_dir: Path) -> None:
    """Register the static-asset mount and the SPA catch-all on *target*.

    Takes the app and the directory as arguments rather than reading the
    module globals so the production wiring can be exercised against a
    throwaway ``dist`` — which is the other half of #285. This code used to be
    reachable only through the ``if (DIST_DIR / "index.html").exists()``
    branch below, so every test of it was either skipped or subtly wrong on a
    checkout whose frontend had never been built, and CI's checkout never is.
    """
    # Vite emits content-hashed asset filenames (e.g. index-LKCMvfbh.js), so a
    # given URL's bytes never change — cache them aggressively & immutably.
    class _ImmutableStaticFiles(StaticFiles):
        def file_response(self, *args, **kwargs):
            resp = super().file_response(*args, **kwargs)
            resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
            return resp

    target.mount(
        "/assets",
        _ImmutableStaticFiles(directory=dist_dir / "assets"),
        name="assets",
    )

    # index.html, by contrast, must NEVER be cached: it's the only file that
    # references the current hashed bundles by name. If a browser serves a
    # stale index.html after an upgrade, it loads an OLD bundle against the NEW
    # backend — and that old bundle predates the session-token handshake, so
    # every WebSocket / mutating request is rejected 403 ("loads but the Run
    # button does nothing"). `no-cache` forces revalidation on every load so
    # the document always matches the running server.
    index_headers = {"Cache-Control": "no-cache, no-store, must-revalidate"}

    @target.get("/{full_path:spa_path}", include_in_schema=False)
    async def spa_fallback(full_path: str):
        # Belt and braces: unreachable while the convertor above holds, and
        # kept because the failure it guards against is silent. If the pattern
        # ever stops excluding these, an /api typo would start answering 200
        # index.html — a frontend fetch() would then parse HTML as JSON and
        # report something unrelated, instead of the 404 it asked for.
        if full_path.startswith(NON_SPA_PREFIXES):
            raise HTTPException(status_code=404, detail="Not Found")
        # Defence against path traversal: resolve the candidate and confirm
        # it's still inside dist_dir. Browsers normalise ``..`` segments
        # before sending, but ``curl --path-as-is`` and other tools don't,
        # and a stray ``..`` would previously let local processes read any
        # file the server's UID could open.
        dist_resolved = dist_dir.resolve()
        candidate = (dist_dir / full_path).resolve()
        try:
            candidate.relative_to(dist_resolved)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid path")
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(dist_dir / "index.html", headers=index_headers)


# Outermost of the added middleware (only the security headers, installed
# above around the whole stack, are further out): gzip whole JSON/text
# bodies and the SPA's text bundles for non-loopback clients only; streams,
# ranged requests, binary downloads and loopback traffic pass through
# untouched. See core/compression.py for what is and is not compressed, and
# why.
from .core.compression import JsonGZipMiddleware  # noqa: E402

app.add_middleware(JsonGZipMiddleware)

if (DIST_DIR / "index.html").exists():
    mount_spa(app, DIST_DIR)
