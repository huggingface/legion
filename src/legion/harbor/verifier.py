"""legion's Harbor verifier, loaded through `VerifierConfig.import_path` (build_trial_config sets
it for every Trial: `VERIFIER`).

Harbor 0.25.0's Verifier resolves a task's `[verifier.env]` `${NAME}` from os.environ. A Slurm
worker reads its secrets from LEGION_WORKER_SECRETS_FILE and removes them from os.environ
(legion.secrets_file), so a judge's `${JUDGE_API_KEY:-}` resolved to an empty key there. This one
resolves them through `secret_env()` (the file's secrets over os.environ; on local and HF Jobs
workers, os.environ itself), when the verifier runs and for its own exec only: nothing goes back
into os.environ, so the agent phase and the worker's other Trials never see them.

A value that is a secret (its `${NAME}` is the task's declared `task.secrets`, one of the
worker's secrets file, or a sensitive-looking name such as `*_API_KEY`) goes on the exec's
command line by name only (envs._EnvOffArgv), and is replaced by `[REDACTED]` in the files the
verifier leaves in the Trial's `verifier/` dir. Harbor scrubs the Trial's files at its end too,
but from os.environ only."""

from harbor.models.task.verifier_mode import resolve_verifier_environment_definition
from harbor.models.verifier.result import VerifierResult
from harbor.utils.env import get_required_host_vars, is_bool_env_value, is_sensitive_env_key
from harbor.utils.redaction import scrub_file_text
from harbor.verifier import verifier

from legion import secrets_file

VERIFIER = "legion.harbor.verifier:Verifier"


def resolve(env, source, secret_names=()):
    """Harbor's `resolve_env_vars` for `env`, reading `${NAME}` from `source`: (the resolved env,
    the keys whose value is a secret). A `${NAME}` that `source` lacks and has no default raises
    ValueError, as in Harbor."""
    resolved, secret = {}, set()
    for key, value in env.items():
        ref = get_required_host_vars({key: value})
        if not ref:  # a literal
            resolved[key] = value
            continue
        ((name, default),) = ref
        if name in source:
            resolved[key] = source[name]
            if name in secret_names or is_sensitive_env_key(name) or is_sensitive_env_key(key):
                secret.add(key)
        elif default is not None:
            resolved[key] = default
        else:
            raise ValueError(f"Environment variable '{name}' not found in host environment")
    return resolved, secret


class Verifier(verifier.Verifier):
    """Harbor 0.25.0's Verifier with `[verifier.env]` resolved through `secret_env()`.
    `secrets`: the spec's `task.secrets` (VerifierConfig.kwargs)."""

    def __init__(self, *args, secrets=(), skip_tests_upload=None, **kwargs):
        if skip_tests_upload is None:
            # Harbor 0.25.0's factory drops it for an import_path verifier: a separate verifier
            # whose image bundles the tests (Trial._run_separate_verifier) needs it
            task, step = kwargs["task"], kwargs.get("step_name")
            step_cfg = next((s for s in task.config.steps or [] if s.name == step), None)
            definition = resolve_verifier_environment_definition(task.config, task.paths, step_cfg)
            skip_tests_upload = definition is not None and definition.bundled_tests
        super().__init__(*args, skip_tests_upload=skip_tests_upload, **kwargs)
        self._task_secrets = frozenset(secrets)

    async def verify(self) -> VerifierResult:
        env = {**self.task.config.verifier.env, **(self.verifier_env or {}), **self.override_env}
        names = self._task_secrets | secrets_file.names()
        resolved, secret = resolve(env, secrets_file.secret_env(), names)
        # Harbor resolves again: every key is now a literal (the task's own ones overridden)
        self.verifier_env, self.override_env = resolved, {}
        if keep_off_argv := getattr(self.environment, "keep_off_argv", None):  # docker, podman
            keep_off_argv(secret)
        values = sorted({v for k in secret if (v := resolved[k]) and not is_bool_env_value(v)},
                        key=len, reverse=True)
        try:
            return await super().verify()
        finally:
            if values:
                self._scrub(values)

    def _scrub(self, values):
        for path in self.trial_paths.verifier_dir.rglob("*"):
            if not path.is_file() or path.is_symlink():
                continue
            try:
                text = path.read_text()
            except (OSError, UnicodeDecodeError):  # binary: left alone, as Harbor does
                continue
            if (scrubbed := scrub_file_text(path, text, values)) != text:
                path.write_text(scrubbed)
