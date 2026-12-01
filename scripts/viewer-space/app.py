"""Legion run viewer: Harbor's own viewer (`harbor view`) over private datasets that
`legion export --push` wrote, read-only, on a private Docker Space (docs/export.md).

Env: LEGION_VIEWER_DATASETS (comma-separated dataset repos; the first is the default),
HF_TOKEN (a Space secret that can read them; huggingface_hub reads it, nothing here prints it),
LEGION_VIEWER_REFRESH_S (how often a changed dataset is downloaded again, default 600; 0 or less:
never), LEGION_VIEWER_DIR (where the datasets go, default /tmp/legion-viewer).

Each dataset gets its own Harbor app over its own folder. A viewer picks one with the selector
the page shows (a cookie), or with /_legion/use/<n>. Only GET and HEAD reach Harbor, and none of
its run, upload, stream, login, LLM-summary or API-docs routes do: the Space only shows what the
datasets hold. A refresh downloads the new revision into a new folder and swaps the app.
"""

from __future__ import annotations

import html
import json
import logging
import math
import os
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path

import harbor.viewer
import uvicorn
from harbor.viewer.server import create_app
from huggingface_hub import HfApi, snapshot_download
from starlette.requests import cookie_parser

log = logging.getLogger("legion-viewer")
DATASETS = list(dict.fromkeys(  # in order, each once
    d.strip() for d in os.environ.get("LEGION_VIEWER_DATASETS", "").split(",") if d.strip()))
ROOT = Path(os.environ.get("LEGION_VIEWER_DIR", "/tmp/legion-viewer"))
COOKIE = "legion_dataset"
STATIC = Path(harbor.viewer.__file__).parent / "static"  # the built frontend `harbor view` serves
READ = {"GET", "HEAD"}
# Harbor routes that write, launch jobs, stream, call an LLM, sign in to Harbor's hosted
# platform, or describe the API
BLOCKED = re.compile(r"^/(api/run|api/auth|auth/|docs|redoc|openapi\.json)"
                     r"|^/api/jobs/[^/]+(/trials/[^/]+)?/(upload|stream|summarize)")
STATIC_PATHS = re.compile(r"^/(api/|assets/|fonts/|favicon\.)")  # passed through as they are
# Hide Harbor's buttons for what this Space refuses, and add the dataset selector
INJECT = """<script>
(function () {
  var hide = /^(New run|(Confirm )?[Dd]elete( \\(\\d+\\))?|Sign in|Sign in to upload|Upload|Generate analysis|Summarize)$/;
  function sweep() {
    document.querySelectorAll("button, a").forEach(function (b) {
      if (hide.test((b.textContent || "").trim())) b.style.display = "none";
    });
  }
  new MutationObserver(sweep).observe(document.documentElement, {childList: true, subtree: true});
  document.addEventListener("DOMContentLoaded", function () {
    sweep();
    var bar = document.createElement("div");
    bar.innerHTML = %s;
    bar.style.cssText = "position:fixed;top:8px;right:12px;z-index:9999;font:12px monospace;"
      + "background:#fff;border:1px solid #ccc;padding:6px 8px;border-radius:4px;color:#111";
    document.body.appendChild(bar);
  });
})();
</script>"""
SETUP = """<!doctype html><meta charset="utf-8"><title>Legion run viewer</title>
<body style="font:15px/1.5 system-ui,sans-serif;max-width:40em;margin:4em auto;padding:0 1em">
<h1>Legion run viewer: not set up</h1><p>%s</p>
<p>In the Space's settings, set <code>LEGION_VIEWER_DATASETS</code> (a variable: the private
datasets <code>legion export --push</code> wrote, comma-separated) and <code>HF_TOKEN</code>
(a secret: a fine-grained <b>read-only</b> token that can read those datasets), then restart the
Space.</p></body>"""


EMPTY = """<!doctype html><meta charset="utf-8"><title>Legion run viewer</title>
<body style="font:15px/1.5 system-ui,sans-serif;max-width:40em;margin:4em auto;padding:0 1em">
<h1>Legion run viewer</h1><p>%s</p>
<p>Export runs with <code>legion export RUN... --out DIR --push ORG/NAME</code> (a private
dataset), add the dataset to the Space's <code>LEGION_VIEWER_DATASETS</code> variable and restart
the Space.</p></body>"""


def refresh_seconds(value: str | None) -> float:
    """LEGION_VIEWER_REFRESH_S: 600 when unset, empty, not a finite number, or over a week; 0 or
    less: no refresh."""
    try:
        seconds = float(value) if value and value.strip() else 600.0
    except ValueError:
        seconds = math.nan
    if not math.isfinite(seconds) or seconds > 7 * 86400:
        log.warning("LEGION_VIEWER_REFRESH_S=%r is not a usable number of seconds: 600 s", value)
        return 600.0
    return seconds


def slug(repo: str) -> str:
    return repo.replace("/", "--")


def download(repo: str, sha: str) -> Path:
    """Revision `sha` of the dataset in a new folder of its own, which Harbor reads as its jobs
    folder: every folder in it is listed as a job, so huggingface_hub's download metadata
    (.cache/) is removed. A failed download removes only that new folder."""
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError(f"{repo}: no revision to download")
    ROOT.mkdir(parents=True, exist_ok=True)
    local = Path(tempfile.mkdtemp(prefix=f"{slug(repo)}-{sha[:12]}-", dir=ROOT))
    try:
        snapshot_download(repo, repo_type="dataset", revision=sha, local_dir=local)
    except BaseException:
        shutil.rmtree(local, ignore_errors=True)
        raise
    shutil.rmtree(local / ".cache", ignore_errors=True)
    return local


class Viewer:
    """ASGI: GET/HEAD only, Harbor's write, stream, login and docs routes refused, one Harbor app
    per dataset chosen by cookie, the selector added to every page."""

    def __init__(self, apps: list, datasets: list[str] | None = None) -> None:
        self.apps = apps
        names = datasets or DATASETS or [f"dataset {i}" for i in range(len(apps))]
        options = "".join(f'<option value="{i}">{html.escape(r)}</option>'
                          for i, r in enumerate(names))
        self.select = ('dataset <select onchange="location.href=\'/_legion/use/\'+this.value">'
                       f"{options}</select>")

    def pick(self, scope) -> int:
        for name, value in scope.get("headers", []):
            if name == b"cookie":
                chosen = cookie_parser(value.decode("latin-1")).get(COOKIE, "")
                if chosen.isascii() and chosen.isdigit() and int(chosen) < len(self.apps):
                    return int(chosen)
        return 0

    def secure(self, scope) -> bool:
        """HTTPS as the browser sees it (a Space serves it behind a proxy, in an iframe): the
        scheme, or the first hop of X-Forwarded-Proto."""
        forwarded = b""
        for name, value in scope.get("headers", []):
            if name.lower() == b"x-forwarded-proto":
                forwarded = value.split(b",")[0].strip().lower()
                break
        return scope.get("scheme") == "https" or forwarded == b"https"

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":  # Harbor's own only reaps streams, which are refused
            return await self._lifespan(receive, send)
        if scope["type"] == "websocket":  # nothing here streams: refused
            return await send({"type": "websocket.close", "code": 1008})
        if scope["type"] != "http":
            return
        path, method = scope["path"], scope["method"]
        if method not in READ or BLOCKED.search(path):
            return await self._plain(send, 403, b"read-only viewer")
        if path.startswith("/_legion/use/"):
            n = path.removeprefix("/_legion/use/").strip("/")
            n = n if n.isascii() and n.isdigit() and int(n) < len(self.apps) else "0"
            # the Space runs in a cross-site iframe on huggingface.co: a cookie it may send back
            flags = "; Secure; SameSite=None; Partitioned" if self.secure(scope) \
                else "; SameSite=Lax"
            await send({"type": "http.response.start", "status": 303, "headers": [
                (b"location", b"/"),
                (b"set-cookie", f"{COOKIE}={n}; Path=/; HttpOnly{flags}".encode())]})
            return await send({"type": "http.response.body", "body": b""})
        n = self.pick(scope)
        if STATIC_PATHS.search(path):
            return await self.apps[n](scope, receive, send)
        await self._page(self.apps[n], n, scope, receive, send)

    async def _plain(self, send, status, body):
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"text/plain")]})
        await send({"type": "http.response.body", "body": body})

    @staticmethod
    async def _lifespan(receive, send):
        message = await receive()
        if message["type"] == "lifespan.startup":
            await send({"type": "lifespan.startup.complete"})
            message = await receive()
        if message["type"] == "lifespan.shutdown":
            await send({"type": "lifespan.shutdown.complete"})

    async def _page(self, app, n, scope, receive, send):
        """A page (index.html for every client route): the script added before </body>."""
        start: dict = {}
        chunks: list[bytes] = []

        async def capture(message):
            if message["type"] == "http.response.start":
                start.update(message)
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))
                if not message.get("more_body"):
                    body = b"".join(chunks)
                    headers = [(k, v) for k, v in start.get("headers", [])
                               if k.lower() != b"content-length"]
                    if any(k.lower() == b"content-type" and b"text/html" in v for k, v in headers):
                        selector = self.select.replace(f'value="{n}"', f'value="{n}" selected')
                        script = INJECT % json.dumps(selector).replace("</", "<\\/")
                        body = body.replace(b"</body>", script.encode() + b"</body>", 1)
                    headers.append((b"content-length", str(len(body)).encode()))
                    await send({**start, "headers": headers})
                    await send({"type": "http.response.body", "body": body})

        await app(scope, receive, capture)


def refresh(viewer: Viewer, shas: dict[str, str], folders: dict[str, Path], every: float) -> None:
    """Download a dataset again when its revision changed (a new export was pushed) into a new
    folder and swap its app in. The old folder is removed a cycle later, once requests that
    were reading it are long done."""
    api, retired = HfApi(), []
    while True:
        time.sleep(every)
        for old in retired:
            shutil.rmtree(old, ignore_errors=True)
        retired = []
        for i, repo in enumerate(DATASETS):
            try:
                sha = api.dataset_info(repo).sha
                if sha == shas.get(repo):
                    continue
                folder = download(repo, sha)
                viewer.apps[i] = create_app(folder, mode="jobs", static_dir=STATIC)
                if (old := folders.get(repo)) is not None:
                    retired.append(old)
                folders[repo], shas[repo] = folder, sha
                log.info("refreshed %s at %s", repo, sha)
            except Exception as e:  # noqa: BLE001 - keep serving the copy we have
                log.warning("refresh of %s failed: %s", repo, type(e).__name__)


def setup_page(reason: str, *, status: int = 503, page: str = SETUP):
    """What the Space serves when it shows no dataset: why, and how to fix it, nothing else."""
    body = (page % html.escape(reason)).encode()

    async def app(scope, receive, send):
        if scope["type"] == "lifespan":
            return await Viewer._lifespan(receive, send)
        if scope["type"] == "websocket":
            return await send({"type": "websocket.close", "code": 1008})
        if scope["type"] != "http":
            return
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"text/html; charset=utf-8")]})
        await send({"type": "http.response.body", "body": body})

    return app


def load() -> tuple[object, dict[str, str], dict[str, Path]]:
    """The viewer over every dataset, or the setup page saying what is missing."""
    if not DATASETS:  # nothing exported yet, or every dataset was retired: not an error
        return setup_page("No runs to show yet.", status=200, page=EMPTY), {}, {}
    if not os.environ.get("HF_TOKEN"):
        return setup_page("The HF_TOKEN secret is not set: set a read-only token."), {}, {}
    api, shas, folders, apps = HfApi(), {}, {}, []
    for repo in DATASETS:
        try:
            shas[repo] = api.dataset_info(repo).sha
            folders[repo] = download(repo, shas[repo])
            apps.append(create_app(folders[repo], mode="jobs", static_dir=STATIC))
        except Exception as e:  # noqa: BLE001 - a 401/404 here: say so instead of crashing
            log.warning("cannot read %s: %s", repo, type(e).__name__)
            return setup_page(f"HF_TOKEN cannot read the dataset {repo} "
                              f"({type(e).__name__}). Set a read-only token that can."), {}, {}
        log.info("serving %s at %s", repo, shas[repo])
    return Viewer(apps), shas, folders


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    for name in ("httpx", "httpx2", "huggingface_hub"):  # one line per downloaded file
        logging.getLogger(name).setLevel(logging.WARNING)
    app, shas, folders = load()
    every = refresh_seconds(os.environ.get("LEGION_VIEWER_REFRESH_S"))
    if shas and every > 0:
        threading.Thread(target=refresh, args=(app, shas, folders, max(every, 30.0)),
                         daemon=True).start()
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")),
                log_level="warning", proxy_headers=True, forwarded_allow_ips="*")


if __name__ == "__main__":
    main()
