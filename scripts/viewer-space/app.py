"""Legion run viewer: Harbor's own viewer (`harbor view`) over private datasets that
`legion export --push` wrote, read-only, on a private Docker Space (docs/export.md).

Env: LEGION_VIEWER_DATASETS (comma-separated dataset repos; the first is the default),
HF_TOKEN (a Space secret that can read them; huggingface_hub reads it, nothing here prints it),
LEGION_VIEWER_REFRESH_S (how often a changed dataset is downloaded again, default 600),
LEGION_VIEWER_DIR (where the datasets go, default /tmp/legion-viewer).

Each dataset gets its own Harbor app over its own folder. A viewer picks one with the selector
the page shows (a cookie), or with /_legion/use/<n>. Only GET and HEAD reach Harbor, and none of
its run, upload, login or LLM-summary routes do: the Space only shows what the datasets hold.
"""

from __future__ import annotations

import html
import logging
import os
import shutil
import threading
import time
from http.cookies import SimpleCookie
from pathlib import Path

import harbor.viewer
import uvicorn
from harbor.viewer.server import create_app
from huggingface_hub import HfApi, snapshot_download

log = logging.getLogger("legion-viewer")
DATASETS = [d.strip() for d in os.environ.get("LEGION_VIEWER_DATASETS", "").split(",") if d.strip()]
ROOT = Path(os.environ.get("LEGION_VIEWER_DIR", "/tmp/legion-viewer"))
REFRESH_S = float(os.environ.get("LEGION_VIEWER_REFRESH_S", "600"))
COOKIE = "legion_dataset"
STATIC = Path(harbor.viewer.__file__).parent / "static"  # the built frontend `harbor view` serves
# Harbor routes that write, launch jobs, call an LLM or sign in to Harbor's hosted platform
BLOCKED = ("/api/run", "/api/auth", "/auth/")
READ = {"GET", "HEAD"}
# Hide Harbor's buttons for what this Space refuses, and add the dataset selector
INJECT = """<script>
(function () {
  var hide = /^(New run|Delete|Sign in|Sign in to upload|Upload|Generate analysis|Summarize)$/;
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


def slug(repo: str) -> str:
    return repo.replace("/", "--")


def download(repo: str) -> Path:
    """The dataset in its own folder, which Harbor reads as its jobs folder: every folder in it is
    listed as a job, so huggingface_hub's download metadata (.cache/) is removed."""
    local = ROOT / slug(repo)
    snapshot_download(repo, repo_type="dataset", local_dir=local)
    shutil.rmtree(local / ".cache", ignore_errors=True)
    return local


def refresh(shas: dict[str, str]) -> None:
    """Download a dataset again when its revision changed (a new export was pushed)."""
    api = HfApi()
    while True:
        time.sleep(REFRESH_S)
        for repo in DATASETS:
            try:
                sha = api.dataset_info(repo).sha
                if sha != shas.get(repo):
                    download(repo)
                    shas[repo] = sha
                    log.info("refreshed %s at %s", repo, sha)
            except Exception as e:  # noqa: BLE001 - keep serving the copy we have
                log.warning("refresh of %s failed: %s", repo, type(e).__name__)


class Viewer:
    """ASGI: GET/HEAD only, Harbor's write and login routes refused, one Harbor app per dataset
    chosen by cookie, the selector added to the page."""

    def __init__(self, apps: list) -> None:
        self.apps = apps
        options = "".join(
            f'<option value="{i}">{html.escape(repo)}</option>' for i, repo in enumerate(DATASETS))
        select = ('dataset <select onchange="location.href=\'/_legion/use/\'+this.value">'
                  f"{options}</select>")
        self.select = select

    def pick(self, scope) -> int:
        for name, value in scope.get("headers", []):
            if name == b"cookie":
                morsel = SimpleCookie(value.decode("latin-1")).get(COOKIE)
                if morsel and morsel.value.isdigit() and int(morsel.value) < len(self.apps):
                    return int(morsel.value)
        return 0

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.apps[0](scope, receive, send)
        path, method = scope["path"], scope["method"]
        if path.startswith("/_legion/use/"):
            n = path.rsplit("/", 1)[-1]
            n = n if n.isdigit() and int(n) < len(self.apps) else "0"
            await send({"type": "http.response.start", "status": 303, "headers": [
                (b"location", b"/"), (b"set-cookie", f"{COOKIE}={n}; Path=/; SameSite=Lax".encode())]})
            return await send({"type": "http.response.body", "body": b""})
        if method not in READ or path.startswith(BLOCKED):
            await send({"type": "http.response.start", "status": 403,
                        "headers": [(b"content-type", b"text/plain")]})
            return await send({"type": "http.response.body", "body": b"read-only viewer"})
        n = self.pick(scope)
        if path.startswith("/api/") or "." in path.rsplit("/", 1)[-1]:
            return await self.apps[n](scope, receive, send)
        await self._page(self.apps[n], n, scope, receive, send)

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
                        script = INJECT % repr(selector).replace("</", "<\\/")
                        body = body.replace(b"</body>", script.encode() + b"</body>", 1)
                    headers.append((b"content-length", str(len(body)).encode()))
                    await send({**start, "headers": headers})
                    await send({"type": "http.response.body", "body": body})

        await app(scope, receive, capture)


SETUP = """<!doctype html><meta charset="utf-8"><title>Legion run viewer</title>
<body style="font:15px/1.5 system-ui,sans-serif;max-width:40em;margin:4em auto;padding:0 1em">
<h1>Legion run viewer: not set up</h1><p>%s</p>
<p>In the Space's settings, set <code>LEGION_VIEWER_DATASETS</code> (a variable: the private
datasets <code>legion export --push</code> wrote, comma-separated) and <code>HF_TOKEN</code>
(a secret: a fine-grained <b>read-only</b> token that can read those datasets), then restart the
Space.</p></body>"""


def setup_page(reason: str):
    """What the Space serves when it cannot read its datasets: how to fix it, nothing else."""
    body = (SETUP % html.escape(reason)).encode()

    async def app(scope, receive, send):
        if scope["type"] != "http":
            return
        await send({"type": "http.response.start", "status": 503,
                    "headers": [(b"content-type", b"text/html; charset=utf-8")]})
        await send({"type": "http.response.body", "body": body})

    return app


def load() -> tuple[object, dict[str, str]]:
    """The viewer over every dataset, or the setup page saying what is missing."""
    if not DATASETS:
        return setup_page("LEGION_VIEWER_DATASETS is not set."), {}
    if not os.environ.get("HF_TOKEN"):
        return setup_page("The HF_TOKEN secret is not set: set a read-only token."), {}
    api, shas, apps = HfApi(), {}, []
    for repo in DATASETS:
        try:
            shas[repo] = api.dataset_info(repo).sha
            apps.append(create_app(download(repo), mode="jobs", static_dir=STATIC))
        except Exception as e:  # noqa: BLE001 - a 401/404 here: say so instead of crashing
            log.warning("cannot read %s: %s", repo, type(e).__name__)
            return setup_page(f"HF_TOKEN cannot read the dataset {repo} "
                              f"({type(e).__name__}). Set a read-only token that can."), {}
        log.info("serving %s at %s", repo, shas[repo])
    return Viewer(apps), shas


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    for name in ("httpx", "httpx2", "huggingface_hub"):  # one line per downloaded file
        logging.getLogger(name).setLevel(logging.WARNING)
    app, shas = load()
    if shas:
        threading.Thread(target=refresh, args=(shas,), daemon=True).start()
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")),
                log_level="warning")


if __name__ == "__main__":
    main()
