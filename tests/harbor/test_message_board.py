import asyncio
import json
import os
import shlex
import sqlite3
import stat
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest
from msgboard.client import BoardError, Client
from msgboard.config import DB_NAME
from msgboard.store import PRESENCE_FIELDS, save_presence

from legion.harbor.config import BUILTIN
from legion.harbor.instructions import build_agent_instructions
from legion.harbor.repo_checkpoint import RepoCheckpoint
from legion.harbor.tools.bundle import build_tool_bundle
from legion.harbor.tools.runner import load_module

TOOLS_DIR = BUILTIN / "tools"
board_tools = load_module(TOOLS_DIR / "message_board.py")
BoardResource = load_module(BUILTIN / "resources" / "message_board.py").Resource
Gateway = load_module(BUILTIN / "resources" / "gateway.py").Resource


def BoardRuntime(state_dir):
    return BoardResource({}, state_dir=state_dir, agents=[], secrets=[])


@pytest.fixture
async def board(tmp_path, monkeypatch):
    runtime = BoardRuntime(tmp_path / "state")
    try:
        await runtime.start()
        monkeypatch.setenv("MSGBOARD_URL", runtime.url)
        monkeypatch.delenv("MSGBOARD_SOCKET", raising=False)
        yield runtime
    finally:
        await runtime.stop()


async def test_agent_created_channels_permissions_retry_and_export(
    board, tmp_path, monkeypatch
):
    a, b = board.provision(["agent-001", "agent-002"])
    monkeypatch.setenv("MSGBOARD_TOKEN", a["token"])
    created = board_tools.create_channel("findings", private=True)
    channel_id = created.get("channel", created)["id"]
    with Client(board.url, b["token"]) as peer:
        with pytest.raises(BoardError):
            peer.channel_id("findings")
    board_tools.invite("findings", "agent-002")
    first = board_tools.post("answer=42", "findings", request_id="logical-post")
    again = board_tools.post("answer=42", "findings", request_id="logical-post")
    assert first == again
    assert len(board_tools.agents()["agents"]) == 2
    monkeypatch.setenv("MSGBOARD_TOKEN", b["token"])
    assert len(board_tools.read("findings")["messages"]) == 1
    with Client(board.url, b["token"]) as peer:
        assert peer.channel_id("findings") == channel_id
    await board.export(tmp_path)
    exported = [
        json.loads(line) for line in (tmp_path / "board.jsonl").read_text().splitlines()
    ]
    assert any(row["message"]["body"] == "answer=42" for row in exported)
    serialized = (tmp_path / "channels.json").read_text() + (
        tmp_path / "board.jsonl"
    ).read_text()
    assert all(secret not in serialized for secret in board.secrets)


async def test_post_from_a_file_and_unread_compact_reads(board, tmp_path, monkeypatch):
    monkeypatch.setattr(board_tools, "UNREAD_DIR", tmp_path / "unread")
    a, b = board.provision(["agent-001", "agent-002"])
    monkeypatch.setenv("MSGBOARD_TOKEN", a["token"])
    message = tmp_path / "msg.txt"
    message.write_text("x = $a'b$ and \\frac{1}{2}, \"quoted\"\n")
    first = board_tools.post(path=str(message))
    assert first["body"] == "x = $a'b$ and \\frac{1}{2}, \"quoted\""
    with pytest.raises(ValueError, match="exactly one of text or path"):
        board_tools.post("both", path=str(message))

    monkeypatch.setenv("MSGBOARD_TOKEN", b["token"])
    assert board_tools.read(unread=True, compact=True)["messages"] == [
        f"#{first['id']} agent-001: {first['body']}"]
    assert board_tools.read(unread=True)["messages"] == []  # its place is kept
    mine = board_tools.post("I get 7", reply_to=first["id"])
    assert board_tools.wait(timeout=0, unread=True, compact=True)["messages"] == [
        f"#{mine['id']} agent-002 (you) (reply to #{first['id']}): I get 7"]
    assert len(board_tools.read()["messages"]) == 2  # the default read is unchanged


async def test_failed_compact_unread_call_leaves_its_page_unread(board, tmp_path, monkeypatch):
    monkeypatch.setattr(board_tools, "UNREAD_DIR", tmp_path / "unread")
    a, b = board.provision(["agent-001", "agent-002"])
    monkeypatch.setenv("MSGBOARD_TOKEN", a["token"])
    posted = [board_tools.post(f"m{i}")["id"] for i in range(3)]
    monkeypatch.setenv("MSGBOARD_TOKEN", b["token"])

    def me_fails(self):  # the board answers /me with an error after the page was fetched
        raise BoardError(500, "internal", "boom")

    for call in (lambda: board_tools.read(unread=True, compact=True),
                 lambda: board_tools.wait(timeout=0, unread=True, compact=True)):
        with monkeypatch.context() as broken:
            broken.setattr(Client, "me", me_fails)
            with pytest.raises(BoardError):
                call()
        shown = call()["messages"]
        assert [int(line.split()[0][1:]) for line in shown] == posted
        for place in board_tools.UNREAD_DIR.glob("*.seq"):  # unread again for the next call
            place.unlink()


async def test_concurrent_unread_reads_show_each_message_once(board, tmp_path, monkeypatch):
    monkeypatch.setattr(board_tools, "UNREAD_DIR", tmp_path / "unread")
    a, b = board.provision(["agent-001", "agent-002"])
    monkeypatch.setenv("MSGBOARD_TOKEN", a["token"])
    posted = [board_tools.post(f"m{i}")["id"] for i in range(24)]
    monkeypatch.setenv("MSGBOARD_TOKEN", b["token"])

    def drain():
        ids = []
        while messages := board_tools.read(unread=True, limit=1)["messages"]:
            ids += [m["id"] for m in messages]
        return ids

    with ThreadPoolExecutor(6) as pool:
        shown = [i for ids in pool.map(lambda _: drain(), range(6)) for i in ids]
    assert sorted(shown) == posted  # none twice, none skipped
    assert not list(board_tools.UNREAD_DIR.glob("*.tmp"))


async def test_compact_read_keeps_pagination(board, tmp_path, monkeypatch):
    a = board.provision(["agent-001"])[0]
    monkeypatch.setenv("MSGBOARD_TOKEN", a["token"])
    board_tools.create_channel("other")
    board_tools.post("elsewhere", "other")  # message ids and general's seqs now differ
    first, second = board_tools.post("one")["id"], board_tools.post("two")["id"]
    page = board_tools.read(limit=1, compact=True)
    full = board_tools.read(limit=1)
    assert (page["next_cursor"], page["has_more"]) == (full["next_cursor"], True)
    assert page["messages"][0].startswith(f"#{first} ")
    after = board_tools.read(after=page["next_cursor"], limit=1, compact=True)
    assert after["messages"][0].startswith(f"#{second} ") and not after["has_more"]


async def test_instruction_examples_run_as_written(board, tmp_path):
    directory = extract_bundle(tmp_path, ["message_board.*"])
    manifest = json.loads((directory / "manifest.json").read_text())
    text = build_agent_instructions("agent-001", {"agent-001": None}, manifest)
    assert "not native tool calls" in text
    assert "bash commands" in text
    script = text.split("```sh\n", 1)[1].split("\n```", 1)[0]
    assert "cat > /tmp/msg.txt <<'EOF'" in script
    assert "legion-tool message_board.post --json '{\"path\": \"/tmp/msg.txt\"}'" in script
    assert '"reply_to": <id>' in text and "numeric ID" in text and "JSON output" in text
    assert "text" in manifest["tools"]["message_board.post"]["parameters"]["properties"]
    identity = board.provision(["agent-001"])[0]
    env = {"MSGBOARD_URL": board.url, "MSGBOARD_TOKEN": identity["token"], "TMPDIR": str(tmp_path)}
    command = f"{shlex.quote(sys.executable)} -S {shlex.quote(str(directory / 'bin/legion-tool'))}"
    script = script.replace("/tmp/msg.txt", str(tmp_path / "msg.txt")).replace("legion-tool", command)
    result = await asyncio.to_thread(
        subprocess.run, ["bash", "-c", script],
        env={**os.environ, **env, "LEGION_TOOLS_MANIFEST": str(directory / "manifest.json")},
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    posted = json.loads(result.stdout)
    assert posted["body"] == "your message"
    for name in ("read", "wait"):
        example = next(line for line in text.splitlines()
                       if f"Example: `legion-tool message_board.{name} " in line)
        args = json.loads(shlex.split(example.split("`")[1])[3])
        assert args == {"unread": True, "compact": True}
        # Avoid waiting for new activity after the first call consumes the message.
        if name == "wait":
            args["timeout"] = 0
        result = invoke_bundle(directory, f"message_board.{name}", args, env)
        assert result.returncode == 0, result.stdout + result.stderr
        if name == "read":
            assert json.loads(result.stdout)["messages"] == [
                f"#{posted['id']} agent-001 (you): {posted['body']}"
            ]
            assert len(list((tmp_path / "legion-board").glob("*.seq"))) == 1
    special = "A 'quote', \"double quotes\", $variable, \\slash\nsecond line"
    special_script = script.replace("your message", special)
    result = await asyncio.to_thread(
        subprocess.run, ["bash", "-c", special_script],
        env={**os.environ, **env, "LEGION_TOOLS_MANIFEST": str(directory / "manifest.json")},
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["body"] == special


def extract_bundle(tmp_path, names):
    bundle = build_tool_bundle(TOOLS_DIR, names, tmp_path / "tools.tar.gz")
    directory = tmp_path / "bundle"
    with tarfile.open(bundle.archive) as archive:
        archive.extractall(directory, filter="data")
    return directory


def invoke_bundle(directory, name, arguments, env):
    return subprocess.run(
        [
            sys.executable,
            "-S",
            str(directory / "bin/legion-tool"),
            name,
            "--json",
            json.dumps(arguments),
        ],
        env={
            **os.environ,
            **env,
            "LEGION_TOOLS_MANIFEST": str(directory / "manifest.json"),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )


async def test_bundle_runs_without_host_environment_and_rejects_unselected_tools(
    board, tmp_path
):
    directory = extract_bundle(tmp_path, ["message_board.post"])
    identity = board.provision(["bundled-agent"])[0]
    env = {"MSGBOARD_URL": board.url, "MSGBOARD_TOKEN": identity["token"]}
    result = invoke_bundle(
        directory, "message_board.post", {"text": "from bundle"}, env
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "from bundle" in result.stdout
    result = invoke_bundle(
        directory, "message_board.create_channel", {"name": "not-selected"}, env
    )
    assert result.returncode == 1
    assert "not selected" in result.stdout
    assert identity["token"] not in result.stdout + result.stderr


async def test_cli_uses_authenticated_socket_and_removes_it(board, tmp_path):
    runtime = BoardRuntime(tmp_path / "other-state")
    directory = extract_bundle(tmp_path, ["message_board.post"])
    try:
        await runtime.start()
        socket_path = runtime.socket_path
        identity = runtime.provision(["socket-agent"])[0]
        result = invoke_bundle(
            directory,
            "message_board.post",
            {"text": "via socket"},
            {
                "MSGBOARD_URL": "http://unreachable.invalid",
                "MSGBOARD_TOKEN": identity["token"],
                "MSGBOARD_SOCKET": str(socket_path),
            },
        )
        assert result.returncode == 0, result.stdout + result.stderr
        with Client(runtime.url, identity["token"]) as client:
            assert (
                client.read(client.channel_id("general"))["messages"][0]["body"]
                == "via socket"
            )
        same = board.provision(["socket-agent"])[0]  # another board: isolated, same name or not
        with Client(board.url, same["token"]) as client:
            assert client.read(client.channel_id("general"))["messages"] == []
        with Client(board.url, identity["token"]) as client, pytest.raises(BoardError):
            client.me()
    finally:
        await runtime.stop()
    assert not socket_path.exists()


def test_url_space_gate_uses_hf_token(tmp_path, monkeypatch):
    monkeypatch.setenv("MSGBOARD_OPERATOR_TOKEN", "board-secret")
    monkeypatch.setenv("HF_TOKEN", "hf-secret")
    runtime = BoardResource({"url": "https://owner-board.hf.space"},
                            state_dir=tmp_path, agents=[], secrets=[])
    monkeypatch.delenv("HF_TOKEN")  # a Slurm worker's secrets file is closed again after
    assert runtime._gate() == {"headers": {"Authorization": "Bearer hf-secret"},
                               "token_header": "X-Msgboard-Token"}
    assert "hf-secret" in runtime.secrets


async def test_agents_get_no_hub_token_so_a_private_url_space_is_refused(
        board, tmp_path, monkeypatch):
    """A private Space's gate takes a Hub token, which agents never get. Agents that mount the
    worker's socket (docker, podman: transport unix) go through its proxy, which adds it (no rules
    to check), and sandboxes behind the worker's gateway go through it (its rules checked; the
    agent holds only its gateway token); agents that call the board directly (http) are refused
    at start. Made public, agents post with their board token alone; the worker keeps its own."""
    import httpx

    url = "https://private-board.hf.space"
    monkeypatch.setenv("MSGBOARD_OPERATOR_TOKEN", board.operator_token)
    monkeypatch.setenv("HF_TOKEN", "hf-gate-secret")
    monkeypatch.delenv("MSGBOARD_SOCKET", raising=False)
    real_client = httpx.Client
    forward = real_client()
    seen, public, waking = [], False, [503, 502]  # the first probes, while the Space wakes
    monkeypatch.setitem(BoardResource._gated.__globals__, "GATE_WAIT", 0)  # its module's

    def gate(request):
        seen.append((request.headers.get("authorization"), request.headers.get("x-msgboard-token")))
        if waking and request.url.path.endswith("/v1/health") and not request.headers.get(
                "authorization"):
            return httpx.Response(waking.pop(0), request=request)
        if not public and request.headers.get("authorization") != "Bearer hf-gate-secret":
            return httpx.Response(401, request=request)
        headers = dict(request.headers)
        board_token = headers.pop("x-msgboard-token", None)
        if board_token:
            headers["authorization"] = f"Bearer {board_token}"
        elif not public:  # a public Space passes the board's own bearer on
            headers.pop("authorization", None)
        headers.pop("host", None)
        response = forward.request(request.method, board.url + request.url.raw_path.decode(),
                                   headers=headers, content=request.content)
        return httpx.Response(response.status_code, headers=response.headers,
                              content=response.content, request=request)

    def gated_client(*args, **kwargs):
        if kwargs.get("base_url") == url or "base_url" not in kwargs:  # the proxy's: no base
            kwargs["transport"] = httpx.MockTransport(gate)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", gated_client)
    proxied = BoardResource({"url": url}, state_dir=tmp_path / "proxied", agents=["agent-001"],
                            secrets=[])  # transport unix: docker, podman
    try:
        await proxied.start()
        binding = proxied.bind("agent-001")
        env, (mount,) = binding["env"], binding["mounts"]
        assert env["MSGBOARD_TOKEN"] == "via-proxy" and "hf-gate-secret" not in json.dumps(binding)
        for key, value in {**env, "MSGBOARD_SOCKET": mount["source"]}.items():
            monkeypatch.setenv(key, value)
        board_tools.post("through the proxy")
        token = proxied.credentials["agent-001"]["token"]
        assert seen[-1] == ("Bearer hf-gate-secret", token)  # the gate's and the agent's own
        with Client(board.url, board.operator_token) as client:
            assert client.read(client.channel_id("general"))["messages"][-1]["body"] == "through the proxy"
    finally:
        await proxied.stop()
        monkeypatch.delenv("MSGBOARD_SOCKET")
    relayed = BoardResource({"url": url, "transport": "gateway", "rules": {"max_len": 30}},
                            state_dir=tmp_path / "relayed", agents=["agent-001"], secrets=[])
    gateway = Gateway({"port": 0}, state_dir=tmp_path / "gateway", agents=[], secrets=[])
    gateway.board = relayed
    try:
        await relayed.start()
        await gateway.start()
        assert relayed.bind("agent-001")["env"] == {}
        env = gateway.bind("agent-001")["env"]
        token = relayed.credentials["agent-001"]["token"]
        assert env == {"MSGBOARD_URL": f"{gateway.url}/board", "MSGBOARD_TOKEN": env["MSGBOARD_TOKEN"],
                       "MSGBOARD_TOKEN_HEADER": "X-World-Token"}
        assert token not in json.dumps(env) and "hf-gate-secret" not in json.dumps(env)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        await asyncio.to_thread(board_tools.post, "through the gateway")
        assert seen[-1] == ("Bearer hf-gate-secret", token)  # the gate's and the agent's own
        with pytest.raises(BoardError, match="max_len"):  # its rules, as the socket proxy's
            await asyncio.to_thread(board_tools.post, "x" * 31)
        spoofed = await asyncio.to_thread(  # its routes: never invites, whatever token is sent
            httpx.post, f"{gateway.url}/board/v1/invites", json={}, headers={
                "X-World-Token": env["MSGBOARD_TOKEN"], "X-Msgboard-Token": board.operator_token})
        assert spoofed.status_code == 403
        with Client(board.url, board.operator_token) as client:
            assert client.read(client.channel_id("general"))["messages"][-1]["body"] == "through the gateway"
    finally:
        await gateway.stop()
        await relayed.stop()
        for key in ("MSGBOARD_URL", "MSGBOARD_TOKEN", "MSGBOARD_TOKEN_HEADER"):
            monkeypatch.delenv(key, raising=False)
    resource = BoardResource({"url": url, "transport": "http"},
                             state_dir=tmp_path / "external", agents=["agent-001"], secrets=[])
    try:
        with pytest.raises(RuntimeError, match="private Space, whose gate takes a Hub token"):
            await resource.start()
        public = True
        await resource.start()
        binding = resource.bind("agent-001")
        assert "MSGBOARD_HF_TOKEN" not in binding["env"]
        assert "hf-gate-secret" not in json.dumps(binding)
        for key, value in binding["env"].items():
            monkeypatch.setenv(key, value)
        board_tools.post("public space message")
        assert seen[-1][0] == f"Bearer {binding['env']['MSGBOARD_TOKEN']}"  # no Hub token
        with Client(board.url, board.operator_token) as client:
            assert client.read(client.channel_id("general"))["messages"][-1]["body"] == "public space message"
    finally:
        await resource.stop()
        forward.close()


async def test_a_local_board_through_the_gateway(tmp_path, monkeypatch):
    """A sandbox mounts no socket: the worker's gateway relays its agents to the local board."""
    local = BoardResource({"transport": "gateway"}, state_dir=tmp_path / "board",
                          agents=["agent-001"], secrets=[])
    gateway = Gateway({"port": 0}, state_dir=tmp_path / "gateway", agents=[], secrets=[])
    gateway.board = local
    try:
        await local.start()
        await gateway.start()
        assert local.bind("agent-001")["mounts"] == [] and local.metadata["transport"] == "gateway"
        for key, value in gateway.bind("agent-001")["env"].items():
            monkeypatch.setenv(key, value)
        monkeypatch.delenv("MSGBOARD_SOCKET", raising=False)
        await asyncio.to_thread(board_tools.post, "through the gateway")
        with Client(local.url, local.operator_token) as client:
            assert client.read(client.channel_id("general"))["messages"][-1]["body"] == "through the gateway"
    finally:
        await gateway.stop()
        await local.stop()


async def test_checkpoint_recovers_original_board_sequence_and_timestamps(tmp_path):
    store = RepoCheckpoint(path=tmp_path / "shared" / "board.sqlite3")
    first = BoardResource({"kickoff": "begin"}, state_dir=tmp_path / "first",
                          agents=["agent-001"], secrets=[])
    first.checkpoint_store = store
    await first.start()
    try:
        with Client(first.url, first.credentials["agent-001"]["token"]) as agent:
            general = agent.channel_id("general")
            agent.post(general, "one")
            side = agent.create_channel("side")["id"]
            agent.post(side, "old private workspace")
        await first.checkpoint()
        saved = store.path.stat()
        assert stat.S_IMODE(saved.st_mode) == 0o600
        assert stat.S_IMODE(store.path.parent.stat().st_mode) == 0o700
        await first.checkpoint()
        assert store.path.stat().st_ino == saved.st_ino
        exported = tmp_path / "exported"
        exported.mkdir()
        await first.export(exported)
        previous = [json.loads(line)["message"] for line in
                    (exported / "board.jsonl").read_text().splitlines()]
        with Client(first.url, first.credentials["agent-001"]["token"]) as agent:
            lost = agent.post(general, "lost tail")
        store.writable = False  # Simulate loss after the last successful periodic checkpoint.
    finally:
        await first.stop()

    recovered = BoardResource({"kickoff": "begin"}, state_dir=tmp_path / "replacement",
                              agents=["agent-001"], secrets=[])
    recovered.checkpoint_store = RepoCheckpoint(path=store.path)
    try:
        await recovered.start()
        with Client(recovered.url, recovered.credentials["agent-001"]["token"]) as agent:
            agent.post(general, "new")
        await recovered.export(exported)
        messages = [json.loads(line)["message"] for line in
                    (exported / "board.jsonl").read_text().splitlines()]
        by_id = {m["id"]: m for m in messages}
        assert len(messages) == len(by_id) == len(previous) + 1
        for before in previous:
            after = by_id[before["id"]]
            assert (after["seq"], after["created_at"], after["body"]) == (
                before["seq"], before["created_at"], before["body"])
        latest = by_id[max(by_id)]
        assert latest["body"] == "new"
        assert latest["id"] > lost["id"] and latest["seq"] > lost["seq"]
    finally:
        await recovered.stop()


async def test_invalid_board_checkpoint_stays_out_of_live_data(tmp_path):
    path = tmp_path / "invalid.sqlite3"
    path.write_bytes(b"invalid")
    board = BoardRuntime(tmp_path / "worker")
    board.checkpoint_store = RepoCheckpoint(path=path)
    try:
        with pytest.raises(RuntimeError, match="Invalid board checkpoint.*invalid.sqlite3"):
            await board.start()
        assert not list(board.data_dir.iterdir())
    finally:
        await board.stop()


async def test_checkpoint_skips_periodic_presence_writes_and_saves_new_messages(tmp_path):
    resource = BoardResource({}, state_dir=tmp_path / "board", agents=["agent-001"], secrets=[])
    store = RepoCheckpoint(path=tmp_path / "shared" / "board.sqlite3")
    resource.checkpoint_store = store
    await resource.start()
    try:
        await resource.checkpoint()
        before = store.path.stat().st_ino
        with closing(sqlite3.connect(resource.data_dir / DB_NAME, timeout=2)) as conn:
            agent_id = conn.execute(
                "SELECT id FROM principals WHERE external_id = 'agent-001'").fetchone()[0]
            # Write both tables through the same store operation as the presence loop.
            for minute in range(1, 4):
                at = minute * 60
                entry = dict.fromkeys(PRESENCE_FIELDS) | {"last_seen_at": at, "last_poll_at": at}
                with conn:
                    save_presence(conn, {agent_id: entry}, {minute: (at, 1)})
                await resource.checkpoint()
                assert store.path.stat().st_ino == before
        with Client(resource.url, resource.credentials["agent-001"]["token"]) as agent:
            message = agent.post(agent.channel_id("general"), "durable change")
        await resource.checkpoint()
        assert store.path.stat().st_ino != before
        with closing(sqlite3.connect(store.path)) as conn:
            assert conn.execute("SELECT body FROM messages WHERE id = ?", (message["id"],)).fetchone() == (
                "durable change",)
    finally:
        await resource.stop()


async def test_checkpoint_after_server_exit_and_recovery_over_stale_node_data(tmp_path):
    path = tmp_path / "shared" / "board.sqlite3"
    first = BoardResource({}, state_dir=tmp_path / "node-a", agents=["agent-001"], secrets=[])
    first.checkpoint_store = RepoCheckpoint(path=path)
    await first.start()
    assert path.exists()  # Initial checkpoint precedes provisioning.
    with Client(first.url, first.credentials["agent-001"]["token"]) as agent:
        channel = agent.channel_id("general")
        agent.post(channel, "node a")
    await first.checkpoint()
    first.checkpoint_store.writable = False
    await first.stop()

    second = BoardResource({}, state_dir=tmp_path / "node-b", agents=["agent-001"], secrets=[])
    second.checkpoint_store = RepoCheckpoint(path=path)
    await second.start()
    with Client(second.url, second.credentials["agent-001"]["token"]) as agent:
        agent.post(channel, "node b")
    second.process.kill()
    await second.process.wait()
    await second.checkpoint()
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT count(*) FROM messages WHERE body = 'node b'").fetchone() == (1,)
    await second.stop()

    replacement = BoardResource({}, state_dir=tmp_path / "node-a", agents=["agent-001"], secrets=[])
    replacement.checkpoint_store = RepoCheckpoint(path=path)
    try:
        await replacement.start()
        with closing(sqlite3.connect(replacement.data_dir / DB_NAME)) as conn:
            assert conn.execute("SELECT count(*) FROM messages WHERE body = 'node b'").fetchone() == (1,)
    finally:
        await replacement.stop()


async def test_recovery_removes_unavailable_files(tmp_path):
    path = tmp_path / "shared" / "board.sqlite3"
    board = BoardResource({}, state_dir=tmp_path / "first", agents=["agent-001"], secrets=[])
    board.checkpoint_store = RepoCheckpoint(path=path)
    await board.start()
    try:
        with Client(board.url, board.credentials["agent-001"]["token"]) as agent:
            channel = agent.channel_id("general")
            attachment = agent.upload(channel, b"attachment", filename="a.txt")
            agent.post(channel, "has attachment", attachments=[attachment["id"]])
            agent.storage_put("note.txt", b"content")
        await board.checkpoint()
    finally:
        await board.stop()
    recovered = BoardResource({}, state_dir=tmp_path / "replacement", agents=["agent-001"], secrets=[])
    recovered.checkpoint_store = RepoCheckpoint(path=path)
    try:
        await recovered.start()
        with closing(sqlite3.connect(recovered.data_dir / DB_NAME)) as conn:
            assert conn.execute("SELECT count(*) FROM attachments").fetchone() == (0,)
            assert conn.execute("SELECT count(*) FROM storage_files").fetchone() == (0,)
            assert conn.execute("SELECT attachments FROM messages WHERE body = 'has attachment'").fetchone() == (None,)
    finally:
        await recovered.stop()


async def test_replaced_worker_does_not_overwrite_newer_generation(tmp_path):
    path = tmp_path / "shared" / "board.sqlite3"
    first = BoardResource({}, state_dir=tmp_path / "first", agents=["agent-001"], secrets=[])
    first.checkpoint_store = RepoCheckpoint(path=path)
    await first.start()
    second = BoardResource({}, state_dir=tmp_path / "second", agents=["agent-001"], secrets=[])
    second.checkpoint_store = RepoCheckpoint(path=path)
    try:
        await second.start()
        with Client(second.url, second.credentials["agent-001"]["token"]) as agent:
            agent.post(agent.channel_id("general"), "new worker")
        await second.checkpoint()
        with Client(first.url, first.credentials["agent-001"]["token"]) as agent:
            agent.post(agent.channel_id("general"), "old worker")
        await first.checkpoint()
        assert not first.checkpoint_store.writable
        with closing(sqlite3.connect(path)) as conn:
            assert conn.execute("SELECT body FROM messages WHERE body IN ('new worker', 'old worker')").fetchall() == [
                ("new worker",)]
    finally:
        await first.stop()
        await second.stop()
