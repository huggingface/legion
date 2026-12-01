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
  spec didn't give it, and a setting such as `${JUDGE_MODEL:-kimi}` keeps the task's default
  (a listed name is a secret, redacted everywhere: not for settings).
- LEGION_* names never resolve (compile_spec refuses them in `task.secrets` too).
- A listed value shorter than MIN_SECRET is refused (ValueError): redacting it everywhere would
  mangle the Trial's output, and no key or token is that short.

Nothing goes into os.environ, so the agent phase and the worker's other Trials never see the
values. Each secret goes on the exec's command line by name only (envs._EnvOffArgv), and is
replaced by `[REDACTED]` in the verifier's files when it returns; `scrub_trial` does the same for
the whole Trial dir once the Trial has ended (its log, exception and result), and
`secret_values` gives the values for redacting error messages. Harbor's own scrub reads
os.environ only."""

import asyncio
import codecs
import contextvars
import inspect
import json
import logging
import os
import shutil
import stat
import tempfile
from pathlib import Path

from harbor.models.task.verifier_mode import resolve_verifier_environment_definition
from harbor.models.verifier.result import VerifierResult
from harbor.utils.env import get_required_host_vars
from harbor.verifier import verifier

from legion import secrets_file

log = logging.getLogger(__name__)

VERIFIER = "legion.harbor.verifier:Verifier"
OWN_PREFIX = "LEGION_"  # legion's own variables (its tokens, the worker's settings): never a task's
REDACTED = "[REDACTED]"
# a value from task.secrets is redacted everywhere in the Trial's output: a shorter one (a flag,
# a short model name) would mangle it, so it is refused
MIN_SECRET = 8
CHUNK = 1 << 20  # scrub reads files in pieces of this many bytes
MAX_SCRUB_BYTES = 1 << 30  # larger files are left, with a warning
TMP_PREFIX = ".legion-scrub."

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
            resolved[key] = value = source[name]
            secret.add(key)
            if 0 < len(value) < MIN_SECRET:
                raise ValueError(f"task.secrets: {name}'s value has {len(value)} characters; legion "
                                 f"redacts every listed value in all of the Trial's output, so "
                                 f"one shorter than {MIN_SECRET} is refused: list only secrets "
                                 "(keys, tokens) and leave settings to the task's defaults")
        elif default is not None:
            resolved[key] = default
        else:
            raise ValueError(f"Environment variable '{name}' not found in host environment" + (
                "" if allowed else ": legion's verifier reads only the spec's task.secrets"))
    return resolved, secret


def _forms(values):
    """Each value as it can appear in a file: as written, JSON-escaped (ASCII or not) and as
    repr() writes it; as bytes, longest first."""
    forms = set()
    for v in values:
        forms |= {v, json.dumps(v)[1:-1], json.dumps(v, ensure_ascii=False)[1:-1], repr(v)[1:-1]}
    return sorted((f.encode() for f in forms if f), key=len, reverse=True)


def _replace_all(data, forms):
    for form in forms:
        data = data.replace(form, REDACTED.encode())
    return data


def _chunks(path, forms):
    """`path`'s bytes with `forms` redacted, in CHUNK pieces: the last (longest form - 1) bytes
    wait for the next piece, so a value across a boundary is still found."""
    keep = max(len(f) for f in forms) - 1
    carry = b""
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            buf = _replace_all(carry + chunk, forms)
            cut = max(len(buf) - keep, 0)
            yield buf[:cut]
            carry = buf[cut:]
    yield _replace_all(carry, forms)


def _text(path):
    """Whether `path` looks like text, as Harbor's Trial._scrub_jobs_dir decides from its first
    8 KiB: no NUL, valid UTF-8 (a character cut at the end of the sample allowed)."""
    with path.open("rb") as f:
        sample = f.read(8192)
    if b"\0" in sample:
        return False
    try:
        codecs.getincrementaldecoder("utf-8")().decode(sample, final=False)
    except UnicodeDecodeError:
        return False
    return True


def _holds(path, forms):
    """Whether any of `forms` is in `path`, read in CHUNK pieces."""
    keep = max(len(f) for f in forms) - 1
    carry = b""
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            buf = carry + chunk
            if any(form in buf for form in forms):
                return True
            carry = buf[-keep:] if keep else b""
    return False


def scrub(root, values):
    """Replace `values` with `[REDACTED]` in every text file under `root` (a file with a NUL in
    its first 8 KiB, or not UTF-8, is left alone, as Harbor does), reading each in CHUNK pieces.
    A file over MAX_SCRUB_BYTES is left, with a warning. A changed file is replaced through a
    copy in its folder (a read-only or a container's root-owned file too), else rewritten in
    place; one the worker can do neither for is left, with a warning. Never raises for a file.
    Blocking: async callers run it in a thread."""
    forms = _forms({v for v in values if v})
    if not forms:
        return
    for path in Path(root).rglob("*"):
        if not path.is_file() or path.is_symlink() or path.name.startswith(TMP_PREFIX):
            continue
        try:
            if path.stat().st_size > MAX_SCRUB_BYTES:
                log.warning("%s not scrubbed of the verifier's secrets: over %d bytes", path,
                            MAX_SCRUB_BYTES)
                continue
            if not _text(path) or not _holds(path, forms):
                continue
        except OSError:  # unreadable: left alone, as Harbor does
            continue
        try:
            try:
                _replace(path, forms)
            except PermissionError:  # its folder is not the worker's: the file may still be
                _rewrite(path, forms)
        except OSError as e:
            log.warning("%s keeps a verifier secret: not rewritable (%s)", path,
                        e.strerror or type(e).__name__)


def _replace(path, forms):
    """`path` replaced by its redacted copy, with its mode (needs its folder writable)."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f"{TMP_PREFIX}{path.name}.")
    try:
        with os.fdopen(fd, "wb") as out:
            for piece in _chunks(path, forms):
                out.write(piece)
        os.chmod(tmp, stat.S_IMODE(path.stat().st_mode))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _rewrite(path, forms):
    """`path` rewritten in place with its redacted copy, staged in a private temporary file."""
    with tempfile.TemporaryFile() as staged:
        for piece in _chunks(path, forms):
            staged.write(piece)
        staged.seek(0)
        with path.open("wb") as out:
            shutil.copyfileobj(staged, out)


def _key(trial_dir):
    return Path(trial_dir).resolve()


def secret_values(trial_dir) -> list[str]:
    """The secret values the verifier of the Trial in `trial_dir` resolved, longest first."""
    return sorted(_VALUES.get(_key(trial_dir), ()), key=len, reverse=True)


def scrub_trial(trial_dir) -> list[str]:
    """After the Trial's run() (its environments stopped, its log, exception and result
    written): its verifier's secret values replaced with `[REDACTED]` in every file of the Trial
    dir (`scrub`: blocking, so async callers run it in a thread). Returns them
    (`secret_values`) for the caller's error messages."""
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
        values = {v for k in secret if (v := resolved[k])}
        if values:
            key = _key(self.trial_paths.trial_dir)
            _VALUES[key] = _VALUES.get(key, frozenset()) | values
        token = _RESOLVED.set(True)
        try:
            return await super().verify()
        finally:
            _RESOLVED.reset(token)
            await asyncio.to_thread(scrub, self.trial_paths.verifier_dir, values)
