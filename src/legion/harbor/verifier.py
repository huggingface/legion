"""legion's Harbor verifier, loaded through `VerifierConfig.import_path` (build_trial_config sets
it for every Trial: `VERIFIER`).

Harbor 0.25.0's Verifier resolves a task's `[verifier.env]` `${NAME}` from os.environ, where a
worker keeps its own credentials (LEGION_TOKEN, HF_TOKEN, a sandbox key) and a Slurm worker has
none of its secrets (legion.secrets_file removes them). This one resolves it once, when the
verifier runs and for its own exec only, by one rule:

- `${NAME}` reads the worker's value only for a NAME in the spec's `task.secrets`: the worker's
  secrets file first, then os.environ (an HF Jobs or local worker's secrets). Every such value
  is a secret.
- Any other `${NAME}` is as if unset: `${NAME:-default}` gives its default (a literal, never
  resolved again), `${NAME}` raises Harbor's ValueError. So a task never reads a credential the
  spec didn't give it, and a non-secret such as `${JUDGE_MODEL:-kimi}` keeps its default unless
  the spec lists JUDGE_MODEL too.
- LEGION_* names never resolve (compile_spec refuses them in `task.secrets` too).

Nothing goes into os.environ, so the agent phase and the worker's other Trials never see the
values. Each secret goes on the exec's command line by name only (envs._EnvOffArgv), and is
replaced by `[REDACTED]` in the verifier's files when it returns; `scrub_trial` does the same for
the whole Trial dir once the Trial has ended (its log, exception and result), and
`secret_values` gives the values for redacting error messages. Harbor's own scrub reads
os.environ only."""

import contextvars
import inspect
import logging
import os
import stat
import tempfile
from pathlib import Path

from harbor.models.task.verifier_mode import resolve_verifier_environment_definition
from harbor.models.verifier.result import VerifierResult
from harbor.utils.env import get_required_host_vars, is_bool_env_value
from harbor.utils.redaction import scrub_file_text
from harbor.verifier import verifier

from legion import secrets_file

log = logging.getLogger(__name__)

VERIFIER = "legion.harbor.verifier:Verifier"
OWN_PREFIX = "LEGION_"  # legion's own variables (its tokens, the worker's settings): never a task's
REDACTED = "[REDACTED]"

# Inside Verifier.verify the env is already resolved: Harbor's second pass would expand a
# default that looks like `${OTHER}` from os.environ (past the redaction) or raise on it
_RESOLVED = contextvars.ContextVar("legion_verifier_env_resolved", default=False)
_harbor_resolve_env_vars = verifier.resolve_env_vars


def _resolve_env_vars(env):
    """Harbor's `resolve_env_vars` in harbor.verifier.verifier, except inside legion's verify()."""
    return dict(env) if _RESOLVED.get() else _harbor_resolve_env_vars(env)


verifier.resolve_env_vars = _resolve_env_vars

# trial dir -> the secret values its verifier resolved, for scrub_trial and secret_values (a few
# strings per Trial, kept for the process's life: an ended Trial's error may be read late)
_VALUES: dict[Path, frozenset[str]] = {}


def resolve(env, source, names=()):
    """`env` (a `[verifier.env]`) resolved once: (the resolved env, the keys whose value is a
    secret). `${NAME}` reads `source` only for a NAME in `names` (and never a LEGION_* one);
    otherwise its default, a literal; no default raises ValueError, as in Harbor."""
    resolved, secret = {}, set()
    for key, value in env.items():
        ref = get_required_host_vars({key: value})
        if not ref:  # a literal
            resolved[key] = value
            continue
        ((name, default),) = ref
        allowed = name in names and not name.startswith(OWN_PREFIX)
        if allowed and name in source:
            resolved[key] = source[name]
            secret.add(key)
        elif default is not None:
            resolved[key] = default
        else:
            raise ValueError(f"Environment variable '{name}' not found in host environment" + (
                "" if allowed else ": legion's verifier reads only the spec's task.secrets"))
    return resolved, secret


def scrub(root, values):
    """Replace `values` with `[REDACTED]` in every text file under `root`, as Harbor's
    Trial._scrub_jobs_dir does (a file with a NUL in its first 8 KiB, or not UTF-8, is left
    alone). A file the worker cannot write (read-only, or a container's root-owned one) is
    replaced through a copy in its folder; one it cannot replace either is left, with a
    warning. Never raises for a file."""
    values = sorted({v for v in values if v}, key=len, reverse=True)
    if not values:
        return
    for path in Path(root).rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        try:
            data = path.read_bytes()
            if b"\0" in data[:8192]:
                continue
            text = data.decode("utf-8")
        except (OSError, UnicodeDecodeError):  # unreadable or binary: left alone, as Harbor does
            continue
        if (scrubbed := scrub_file_text(path, text, values)) == text:
            continue
        try:
            try:
                path.write_text(scrubbed, encoding="utf-8")
            except PermissionError:
                _replace(path, scrubbed)
        except OSError as e:
            log.warning("%s keeps a verifier secret: not rewritable (%s)", path,
                        e.strerror or type(e).__name__)


def _replace(path, text):
    """`path` replaced by a new file holding `text`, with its mode (needs its folder writable)."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.chmod(tmp, stat.S_IMODE(path.stat().st_mode))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def secret_values(trial_dir) -> list[str]:
    """The secret values the verifier of the Trial in `trial_dir` resolved, longest first."""
    return sorted(_VALUES.get(Path(trial_dir), ()), key=len, reverse=True)


def scrub_trial(trial_dir) -> list[str]:
    """After the Trial's run() (its environments stopped, its log, exception and result
    written): its verifier's secret values replaced with `[REDACTED]` in every file of the Trial
    dir. Returns them (`secret_values`) for the caller's error messages."""
    values = secret_values(trial_dir)
    scrub(trial_dir, values)
    return values


def redact(text, values):
    """`text` with each of `values` replaced by `[REDACTED]`."""
    for value in sorted(values, key=len, reverse=True):
        text = text.replace(value, REDACTED)
    return text


def _bundled_tests(task, step_name):
    """Harbor 0.25.0's factory drops `skip_tests_upload` for an import_path verifier: a separate
    verifier whose image bundles the tests needs it (as Trial._run_separate_verifier sets it)."""
    step_cfg = next((s for s in task.config.steps or [] if s.name == step_name), None)
    definition = resolve_verifier_environment_definition(task.config, task.paths, step_cfg)
    return definition is not None and definition.bundled_tests


class Verifier(verifier.Verifier):
    """Harbor 0.25.0's Verifier with `[verifier.env]` resolved by the rule above. `secrets`:
    the spec's `task.secrets` (VerifierConfig.kwargs). Takes Harbor's arguments, positional or
    not."""

    def __init__(self, *args, secrets=(), **kwargs):
        bound = inspect.signature(verifier.Verifier).bind(*args, **kwargs)
        if "skip_tests_upload" not in bound.arguments:
            bound.arguments["skip_tests_upload"] = _bundled_tests(
                bound.arguments["task"], bound.arguments.get("step_name"))
        super().__init__(*bound.args, **bound.kwargs)
        self._task_secrets = frozenset(secrets)

    async def verify(self) -> VerifierResult:
        env = {**self.task.config.verifier.env, **(self.verifier_env or {}), **self.override_env}
        resolved, secret = resolve(env, secrets_file.secret_env(), self._task_secrets)
        # every key now a literal (the task's own ones overridden), which Harbor keeps as is
        self.verifier_env, self.override_env = resolved, {}
        if keep_off_argv := getattr(self.environment, "keep_off_argv", None):  # docker, podman
            keep_off_argv(secret)
        values = {v for k in secret if (v := resolved[k]) and not is_bool_env_value(v)}
        if values:
            trial_dir = self.trial_paths.trial_dir
            _VALUES[trial_dir] = _VALUES.get(trial_dir, frozenset()) | values
        token = _RESOLVED.set(True)
        try:
            return await super().verify()
        finally:
            _RESOLVED.reset(token)
            scrub(self.trial_paths.verifier_dir, values)
