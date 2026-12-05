"""Git's SSH transport for the worker-local `local_repo`, over the agent's mounted Unix socket.

Mounted read-only into each task container and run by Git as `GIT_SSH_COMMAND` (Python 3.9+,
standard library only). It never executes the command Git passes: it accepts only the two Git
transport operations on the single repository, sends a one-line routing header to the worker's
server through `LEGION_LOCAL_REPO_SOCKET`, then relays bytes in both directions.
"""

import os
import shlex
import socket
import sys
import threading

HOST, PATH = "legion-local-repo", "/repo.git"
OPERATIONS = {"git-upload-pack": b"upload\n", "git-receive-pack": b"receive\n"}


def main():
    arguments = sys.argv[1:]
    if arguments[:2] == ["-o", "SendEnv=GIT_PROTOCOL"]:
        arguments = arguments[2:]  # the worker's server speaks Git's v0 wire protocol
    if len(arguments) != 2 or arguments[0] != HOST:
        raise SystemExit(f"local_repo: expected a Git SSH request to host {HOST!r}")
    command = shlex.split(arguments[1])
    if len(command) != 2 or command[1] != PATH or command[0] not in OPERATIONS:
        raise SystemExit(f"local_repo: only fetch and push of {PATH} are available")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.connect(os.environ["LEGION_LOCAL_REPO_SOCKET"])
        connection.sendall(OPERATIONS[command[0]])

        def send():
            try:
                while True:
                    data = os.read(sys.stdin.fileno(), 65536)
                    if not data:
                        connection.shutdown(socket.SHUT_WR)
                        return
                    connection.sendall(data)
            except OSError:
                return

        # EOF from Git closes only the write half; the server can still send its pack.
        threading.Thread(target=send, daemon=True).start()
        while True:
            data = connection.recv(65536)
            if not data:
                break
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
