"""scripts/slurm (the generic copies `legion init` makes per run): they parse (and pass
shellcheck when it is installed), and worker.sbatch without a container hands legion-worker its
secrets in a private file only."""

from __future__ import annotations

import base64
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

GENERIC = Path(__file__).parent.parent / "scripts" / "slurm"
SHELL = sorted(p for p in GENERIC.iterdir() if p.suffix in (".sh", ".sbatch"))  # not registries.conf


@pytest.mark.parametrize("name", [p.name for p in SHELL])
def test_generic_scripts_parse(name):
    assert subprocess.run(["bash", "-n", str(GENERIC / name)], check=False).returncode == 0


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="shellcheck not installed")
def test_generic_scripts_pass_shellcheck():
    r = subprocess.run(["shellcheck", "-x", "-S", "warning", *SHELL],
                       cwd=GENERIC, capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stdout


def make_run(tmp_path, legion_worker, env_extra="", cluster_extra=""):
    """A run directory with the generic scripts, a venv of stubs (legion-worker: the given script
    body) and one worker env file. Returns (worker.sbatch, the env file)."""
    run = tmp_path / "run"
    shutil.copytree(GENERIC, run / "slurm")
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    for name, body in [("python", "exit 0"), ("legion", "exit 0"), ("legion-controller", "exit 0"),
                       ("legion-worker", legion_worker)]:
        (venv / "bin" / name).write_text(f"#!/bin/bash\n{body}\n")
        (venv / "bin" / name).chmod(0o755)
    (run / "cluster.env").write_text(f"VENV={venv}\n{cluster_extra}")
    (run / "run.env").write_text("LEGION_TOKEN=tok\nHF_TOKEN=hf_tok\nOPENAI_API_KEY=key\n"
                                 "LEGION_WORLD_ADMIN_TOKEN=admin\n")
    (run / "hosts").mkdir()
    (run / "hosts" / "controller.host").write_text("node1:7999\n")
    (run / "launch").mkdir()
    env_file = run / "launch" / "s-t-w0001-abc.env"
    env_file.write_text(
        "# legion worker env (written by the controller; no secret values).\n"
        "# Secrets this worker expects from the cluster's secrets file: LEGION_TOKEN HF_TOKEN "
        "OPENAI_API_KEY\n"
        "DEADLINE=2026-11-05T00:00:00+00:00\nDRAIN_WINDOW=10m\nLEGION_URL='http://${CTL_HOST}'\n"
        f"SWARM=s\nTYPE=t\n"
        f"WORK_ROOT={tmp_path / 'w' / 'work'}\nWORKER_ID=s-t-w0001\nWORKER_INCARNATION=abc\n"
        + env_extra)
    for f in (run / "cluster.env", run / "run.env", env_file):  # whatever the umask
        f.chmod(0o600)
    return run / "slurm" / "worker.sbatch", env_file


def test_generic_worker_gets_its_secrets_in_a_private_file_only(tmp_path):
    log = tmp_path / "worker.log"
    script, env_file = make_run(tmp_path, f"""\
{{ echo "url=$LEGION_URL ctl=$CTL_HOST env_token=${{LEGION_TOKEN:-none}} admin=${{LEGION_WORLD_ADMIN_TOKEN:-none}}"
  stat -c %a "$LEGION_WORKER_SECRETS_FILE"; cat "$LEGION_WORKER_SECRETS_FILE"; }} > {log}
exit 3""")
    r = subprocess.run(["bash", str(script), str(env_file)],
                       env={"PATH": os.environ["PATH"], "HOME": str(tmp_path)},
                       capture_output=True, text=True, timeout=30, check=False)
    assert r.returncode == 3, r.stdout + r.stderr  # exec: legion-worker's own exit code
    assert log.read_text().splitlines() == [
        "url=http://${CTL_HOST} ctl=node1:7999 env_token=none admin=none", "600",
        "LEGION_TOKEN=tok", "HF_TOKEN=hf_tok", "OPENAI_API_KEY=key"]
    assert "tok" not in r.stdout + r.stderr


PODMAN = """#!/bin/bash
# a podman stub: logs its arguments; `info` prints --root, `unshare CMD` runs CMD
echo "$*" >> {log}
root=
while [ $# -gt 0 ]; do
  case $1 in
    --root) root=$2; shift 2;;
    --runroot|--storage-driver|--storage-opt|--cgroup-manager|--events-backend) shift 2;;
    *) break;;
  esac
done
case ${{1:-}} in
  info)
    [ -z "${{HF_TOKEN:-}}${{LEGION_TOKEN:-}}${{OPENAI_API_KEY:-}}${{LEGION_WORLD_ADMIN_TOKEN:-}}" ] || exit 82
    [ -d "$HOME" ] && [ -d "${{TMPDIR:-/tmp}}" ] && echo "$root";;
  unshare) shift; "$@";;
esac
"""


@pytest.mark.parametrize("controller_home_exists", [True, False])
@pytest.mark.parametrize("auth_source", ["explicit", "runtime", "blank-token"])
def test_harbor_worker_runs_on_the_node_with_the_jobs_own_podman(tmp_path, controller_home_exists,
                                                               auth_source):
    """LEGION_HARNESS=harbor: no container even with an image set; legion-worker runs here with
    the upstream podman setup (this job's storage, podman-compose, health checks), gets its
    secrets in the file only (and the health checks none), git gets the HF token for
    huggingface.co from a 0600 file (never an environment), the worker's preempt exit (75)
    reaches Slurm, and at exit the job's containers are stopped with the job's own wrapper."""
    stubs, log, podman_log = tmp_path / "stubs", tmp_path / "worker.log", tmp_path / "podman.log"
    stubs.mkdir()
    (stubs / "podman").write_text(PODMAN.format(log=podman_log))
    (stubs / "srun").write_text("#!/bin/sh\necho srun >> " + str(podman_log) + "\nexit 9\n")
    for f in stubs.iterdir():
        f.chmod(0o755)
    image = tmp_path / "worker.sqsh"
    image.write_text("")
    health = tmp_path / "health.log"
    runtime = tmp_path / "inherited-runtime"
    (runtime / "containers").mkdir(parents=True)
    auth = runtime / "containers/auth.json" if auth_source == "runtime" else tmp_path / "prior-auth.json"
    other = {"other.example": {"auth": "cHJpb3I6cGFzcw=="}}
    helpers = {"mirror.example": "some-helper"}
    original = {
        "auths": other | {"cr.hf.co": {"identitytoken": "previous-login"},
                          "HTTPS://CR.HF.CO/v2/": {"identitytoken": "previous-legacy-login"},
                          "cr.hf.co/my-org": {"identitytoken": "previous-scoped-login"}},
        "credHelpers": helpers | {"HTTP://CR.HF.CO/v2/": "previous-helper",
                                  "cr.hf.co/my-org": "previous-scoped-helper"},
    }
    auth.write_text(json.dumps(original))
    auth.chmod(0o600)
    blank = auth_source == "blank-token"
    expected_path = shlex.quote(str(auth)) if blank else '"${XDG_RUNTIME_DIR%/*}/auth.json"'
    git_check = ("echo 'no lookup'" if blank else "printf 'protocol=https\\nhost=huggingface.co\\n\\n'"
                 " | git credential fill | grep password=")
    script, env_file = make_run(tmp_path, f"""\
for _ in $(seq 100); do [ -s {health} ] && break; sleep 0.05; done  # the health checks started
{{ echo "compose=$PODMAN_COMPOSE_PROVIDER podman=$(command -v podman) env_token=${{HF_TOKEN:-none}}"
  echo "xdg=$XDG_RUNTIME_DIR git_prompt=$GIT_TERMINAL_PROMPT"
  echo "home=$HOME tmp=${{TMPDIR:-unset}}"
  test "$REGISTRY_AUTH_FILE" = {expected_path} || exit 80
  [ "$(stat -c %a "$REGISTRY_AUTH_FILE")" = 600 ] || exit 81
  [ "$(stat -c %a "${{XDG_RUNTIME_DIR%/*}}/hf-token")" = 600 ] || exit 83
  cat "$REGISTRY_AUTH_FILE"; echo
  podman info --format '{{{{.Store.GraphRoot}}}}'; cat "$LEGION_WORKER_SECRETS_FILE"
  {git_check}
  env | grep -c hf_tok; }} > {log}
exit 75""", env_extra="LEGION_HARNESS=harbor\n", cluster_extra=f"CONTAINER_IMAGE={image}\n")
    if blank:
        run_env = script.parents[1] / "run.env"
        run_env.write_text(run_env.read_text().replace("HF_TOKEN=hf_tok", "HF_TOKEN='  '"))
    venv = script.parents[2] / "venv"
    (venv / "bin" / "podman-compose").write_text("#!/bin/sh\nexit 0\n")
    (venv / "bin" / "podman-compose").chmod(0o755)
    (venv / "bin" / "python").write_text(f'''#!/bin/bash
if [ "$1" = -I ]; then
  [ -z "${{HF_TOKEN:-}}${{LEGION_TOKEN:-}}${{OPENAI_API_KEY:-}}${{LEGION_WORLD_ADMIN_TOKEN:-}}" ] || exit 82
  exec "{sys.executable}" "$@"
fi
echo "$* hf=${{HF_TOKEN:-none}} legion=${{LEGION_TOKEN:-none}}" > {health}
''')
    inherited = tmp_path if controller_home_exists else tmp_path / "controller-node-only"
    env = {"PATH": f"{stubs}:{os.environ['PATH']}", "HOME": str(inherited),
           "TMPDIR": str(inherited), "XDG_RUNTIME_DIR": str(runtime),
           "XDG_CONFIG_HOME": str(tmp_path / "inherited-config")}
    if auth_source != "runtime":
        env["REGISTRY_AUTH_FILE"] = str(auth)
    r = subprocess.run(["bash", str(script), str(env_file)],
                       env=env, capture_output=True, text=True, timeout=30, check=False)
    assert r.returncode == 75, r.stdout + r.stderr  # legion-worker's exit code, through the wait
    compose, xdg, home, registry, graphroot, *secrets, password, in_env = log.read_text().splitlines()
    local = Path(graphroot).parent
    try:
        assert not (local / "hf-token").exists()
        assert not (local / "auth.json").exists()
        expected = (f"home={tmp_path} tmp={tmp_path}" if controller_home_exists
                    else f"home={local}/home tmp=unset")
        assert home == expected
    finally:
        shutil.rmtree(local)  # the job's /tmp takes it on the cluster
    assert (password, in_env) == (("no lookup" if blank else "password=hf_tok"), "0")
    merged = {"auths": other | {"cr.hf.co": {"auth": base64.b64encode(b"oauth2:hf_tok").decode()}},
              "credHelpers": helpers}
    assert json.loads(registry) == (original if blank else merged)
    assert json.loads(auth.read_text()) == original
    assert compose == (f"compose={venv}/bin/podman-compose podman={local}/bin/podman "
                       "env_token=none")
    assert xdg == f"xdg={local}/runtime git_prompt=0" and local.parent == Path("/tmp")
    assert secrets == ["LEGION_TOKEN=tok", "HF_TOKEN=  " if blank else "HF_TOKEN=hf_tok",
                       "OPENAI_API_KEY=key"]
    assert health.read_text() == "-m legion.harbor.podman_healthchecks hf=none legion=none\n"
    calls = podman_log.read_text().splitlines()
    assert "srun" not in calls and all(c.startswith(f"--root {local}/graphroot ") for c in calls)
    assert [c.split("file ", 1)[1].split()[0] for c in calls[-2:]] == ["stop", "rm"]
    assert "tok" not in r.stdout + r.stderr


def test_harbor_worker_gets_the_jobs_sigterm(tmp_path):
    """`--signal=B:TERM@60` reaches only this shell: it forwards TERM to legion-worker, its child
    here (not through slurmd, as a srun step), waits for it and cleans up."""
    stubs, log, ready = tmp_path / "stubs", tmp_path / "worker.log", tmp_path / "ready"
    stubs.mkdir()
    (stubs / "podman").write_text(PODMAN.format(log=tmp_path / "podman.log"))
    (stubs / "podman").chmod(0o755)
    script, env_file = make_run(tmp_path, f"""\
trap 'echo term > {log}; exit 0' TERM
touch {ready}
while :; do sleep 0.05; done""", env_extra="LEGION_HARNESS=harbor\n")
    (script.parents[2] / "venv" / "bin" / "podman-compose").symlink_to("python")
    p = subprocess.Popen(["bash", str(script), str(env_file)], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True,
                         env={"PATH": f"{stubs}:{os.environ['PATH']}", "HOME": str(tmp_path)})
    try:
        for _ in range(200):
            if ready.exists():
                break
            time.sleep(0.05)
        time.sleep(0.2)  # the wait loop's traps are set right after the start
        p.terminate()
        out, _ = p.communicate(timeout=20)
    finally:
        p.kill()
    shutil.rmtree(Path((tmp_path / "podman.log").read_text().split()[1]).parent)  # the job's /tmp
    assert p.returncode == 0 and log.read_text() == "term\n", out
    assert "forwarding to legion-worker" in out


def test_vllm_default_walltime():
    directives = (GENERIC / "serve-vllm.sbatch").read_text().splitlines()
    assert [line for line in directives if line.startswith("#SBATCH --time=")] == [
        "#SBATCH --time=24:00:00"]


def test_vllm_rejects_occupied_port(tmp_path):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        r = subprocess.run(["bash", str(GENERIC / "serve-vllm.sbatch"), "requested"],
                           env={**os.environ, "PORT": str(listener.getsockname()[1])},
                           capture_output=True, text=True, timeout=10, check=False)
    assert r.returncode != 0
    assert "Address already in use" in r.stderr
    assert "serving " not in r.stdout


def test_vllm_preflight_allows_time_wait(tmp_path):
    # Close the accepted connection first, leaving the server side in TIME_WAIT.
    with socket.socket() as listener, socket.socket() as client:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        client.connect(("127.0.0.1", port))
        conn, _ = listener.accept()
        conn.close()
        assert client.recv(1) == b""
    stubs = tmp_path / "bin"
    stubs.mkdir()
    for name, body in {"srun": "exit 1", "mkdir": "exit 0", "sleep": "exit 0"}.items():
        path = stubs / name
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)
    r = subprocess.run(["bash", str(GENERIC / "serve-vllm.sbatch"), "requested"],
                       env={**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}",
                            "PORT": str(port), "USER": "test"},
                       capture_output=True, text=True, timeout=10, check=False)
    assert r.returncode != 0
    assert "exited during startup" in r.stderr, r.stdout + r.stderr
    assert "Cannot start vLLM on port" not in r.stderr


@pytest.mark.parametrize("response,server,expected,args,override", [
    ('{"data": [{"id": "alias"}]}', "/bin/sleep 1", True, ["--served-model-name", "alias"], ""),
    ('{"data": [{"id": "alias"}]}', "/bin/sleep 1", True,
     ["--served_model_name", "old", "--served-model-name=alias"], ""),
    ('{"data": [{"id": "alias"}]}', "/bin/sleep 1", True,
     ["--served-model-name", "old", "--served_model_name", "alias", "another"], ""),
    ('{"data": [{"id": "alias"}]}', "/bin/sleep 1", True, ["--config", "config.yaml"], "alias"),
    ('{"data": [{"id": "other"}]}', "/bin/sleep 1", False, ["--served-model-name", "alias"], ""),
    ('{"data": [{"id": "alias"}]}', "exit 1", False, ["--served-model-name", "alias"], ""),
])
def test_vllm_readiness_checks_model_and_process(tmp_path, response, server, expected, args, override):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    stubs = tmp_path / "bin"
    stubs.mkdir()
    for name, body in {
        "srun": server,
        "curl": f"sleep 0.1\nprintf '%s' '{response}'",
        "sleep": "/bin/sleep 0.1",
        "mkdir": "exit 0",
    }.items():
        path = stubs / name
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)
    r = subprocess.run(["bash", str(GENERIC / "serve-vllm.sbatch"), "requested",
                        *args],
                       env={**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "PORT": str(port),
                            "USER": "test", "READINESS_MODEL_ID": override},
                       capture_output=True, text=True, timeout=10, check=False)
    assert ("serving requested" in r.stdout) is expected, r.stdout + r.stderr
    assert (r.returncode == 0) is expected, r.stdout + r.stderr
    if not expected:
        assert "exited during startup" in r.stderr


def test_controller_sbatch_no_requeue_skips_scontrol_requeue_on_usr1():
    script = (GENERIC / "controller.sbatch").read_text()
    assert 'if [ "${CTL_NO_REQUEUE:-0}" = 1 ]; then' in script
    # Ensure the no-requeue branch returns before calling scontrol requeue.
    usr1 = script.split("on_usr1()", 1)[1].split("on_term()", 1)[0]
    assert usr1.index("CTL_NO_REQUEUE") < usr1.index("return") < usr1.index('\n  scontrol requeue "$SLURM_JOB_ID"')


def test_vllm_revision_and_token_forwarding(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    stubs = tmp_path / "bin"
    stubs.mkdir()
    captured = tmp_path / "args"
    for name, body in {
        "srun": f'printf "%s\\n" "$@" > "{captured}"\n/bin/sleep 1',
        "curl": "printf '%s' '{\"data\":[{\"id\":\"cli-alias\"}]}'",
        "sleep": "/bin/sleep 0.1",
        "mkdir": "exit 0",
    }.items():
        stub = stubs / name
        stub.write_text(f"#!/bin/sh\n{body}\n")
        stub.chmod(0o755)
    r = subprocess.run(["bash", str(GENERIC / "serve-vllm.sbatch"), "local-model",
                        "--served-model-name", "cli-alias", "--revision", "cli-rev"],
                       env={**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}",
                            "PORT": str(port), "USER": "test", "HF_TOKEN": "fake-test-token",
                            "VLLM_REVISION": "env-rev"},
                       capture_output=True, text=True, timeout=10, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    args = captured.read_text().splitlines()
    assert "--container-env=HF_HOME,HF_TOKEN" in args
    assert "fake-test-token" not in args
    assert args[-8:] == ["--revision", "env-rev", "--tokenizer-revision", "env-rev",
                         "--served-model-name", "cli-alias", "--revision", "cli-rev"]


@pytest.mark.parametrize("empty_parsers", [False, True])
def test_vllm_defaults(tmp_path, empty_parsers):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    stubs = tmp_path / "bin"
    stubs.mkdir()
    captured = tmp_path / "args"
    for name, body in {
        "srun": f'printf "%s\\n" "$@" > "{captured}"\n/bin/sleep 1',
        "curl": "printf '%s' '{\"data\":[{\"id\":\"requested\"}]}'",
        "sleep": "/bin/sleep 0.1",
        "mkdir": "exit 0",
    }.items():
        stub = stubs / name
        stub.write_text(f"#!/bin/sh\n{body}\n")
        stub.chmod(0o755)
    env = {key: value for key, value in os.environ.items() if key not in
           {"HF_TOKEN", "VLLM_REVISION", "VLLM_PARSER_ARGS",
            "READINESS_MODEL_ID", "REVISION", "SERVED_MODEL_NAME"}}
    env.update({"PATH": f"{stubs}:{os.environ['PATH']}", "PORT": str(port), "USER": "test"})
    if empty_parsers:
        env["VLLM_PARSER_ARGS"] = ""
    result = subprocess.run(["bash", str(GENERIC / "serve-vllm.sbatch"), "requested"],
                            env=env, capture_output=True, text=True, timeout=10, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    args = captured.read_text().splitlines()
    assert "--container-env=HF_HOME" in args
    assert "--revision" not in args
    assert "--tokenizer-revision" not in args
    if empty_parsers:
        assert "--enable-auto-tool-choice" not in args
    assert "--served-model-name" not in args


@pytest.mark.parametrize("extra,parser,expected", [
    ([], "", ["--tokenizer-revision", "env-rev"]),
    (["--tokenizer", "org/tokenizer"], "", ["--tokenizer", "org/tokenizer"]),
    (["--tokenizer=org/tokenizer"], "", ["--tokenizer=org/tokenizer"]),
    (["--tokenizer-revision", "other"], "", ["--tokenizer-revision", "other"]),
    (["--tokenizer_revision=other"], "", ["--tokenizer_revision=other"]),
    ([], "--tokenizer org/tokenizer", ["--tokenizer", "org/tokenizer"]),
])
def test_vllm_revision_tokenizer_overrides(tmp_path, extra, parser, expected):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    stubs = tmp_path / "bin"
    stubs.mkdir()
    captured = tmp_path / "args"
    for name, body in {
        "srun": f'printf "%s\\n" "$@" > "{captured}"\n/bin/sleep 1',
        "curl": "printf '%s' '{\"data\":[{\"id\":\"requested\"}]}'",
        "sleep": "/bin/sleep 0.1",
        "mkdir": "exit 0",
    }.items():
        stub = stubs / name
        stub.write_text(f"#!/bin/sh\n{body}\n")
        stub.chmod(0o755)
    result = subprocess.run(["bash", str(GENERIC / "serve-vllm.sbatch"), "requested", *extra],
                            env={**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}",
                                 "PORT": str(port), "USER": "test", "VLLM_REVISION": "env-rev",
                                 "VLLM_PARSER_ARGS": parser, "READINESS_MODEL_ID": ""},
                            capture_output=True, text=True, timeout=10, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    args = captured.read_text().splitlines()
    tokenizer_args = [arg for arg in args if arg.startswith("--tokenizer")]
    assert len(tokenizer_args) == 1
    index = args.index(expected[0])
    assert args[index:index + len(expected)] == expected
