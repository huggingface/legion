"""A changing live workspace must not become an empty verifier input."""

import logging
from pathlib import Path

import pytest
from harbor.models.trial.config import ArtifactConfig

from legion.harbor.artifacts import CheckedArtifacts
from legion.harbor.envs import _RetryTransfer


class TransferBackend:
    def __init__(self, codes):
        self.codes = iter(codes)
        self.attempts = 0

    async def _download_dir_with_exclusions_impl(self, *, source_dir, target_dir, exclude, service):
        self.attempts += 1
        code = next(self.codes)
        if code:
            raise RuntimeError(f"Failed to create transfer archive for {source_dir!r} with code {code}: changed")
        (Path(target_dir) / "compile.sh").write_text("submission")


class Transfer(_RetryTransfer, TransferBackend):
    pass


@pytest.mark.parametrize("codes, attempts", [([1, 0], 2), ([1, 1, 0], 3)])
async def test_transfer_retries_changed_files(tmp_path, codes, attempts):
    env = Transfer(codes)
    await env._download_dir_with_exclusions_impl(
        source_dir="/workspace", target_dir=tmp_path, exclude=["executable"], service=None)
    assert (tmp_path / "compile.sh").read_text() == "submission"
    assert env.attempts == attempts


@pytest.mark.parametrize("codes, attempts", [([1, 1, 1], 3), ([2], 1)])
async def test_transfer_does_not_hide_persistent_or_fatal_errors(tmp_path, codes, attempts):
    env = Transfer(codes)
    with pytest.raises(RuntimeError, match="Failed to create transfer archive"):
        await env._download_dir_with_exclusions_impl(
            source_dir="/workspace", target_dir=tmp_path, exclude=["executable"], service=None)
    assert env.attempts == attempts


class ArtifactEnvironment:
    def is_path_mounted(self, source, target):
        return False

    async def service_is_dir(self, path, *, service=None, user=None):
        return path == "/workspace"

    async def service_download_dir_with_exclusions(self, **kwargs):
        raise RuntimeError("transfer failed")

    async def service_download_file(self, *args, **kwargs):
        raise FileNotFoundError("verifier-only log")


async def test_failed_workspace_blocks_separate_verification(tmp_path):
    handler = CheckedArtifacts(artifacts=[
        ArtifactConfig(source="/workspace", exclude=["executable"]),
        "/logs/verifier/reward.txt",
    ], logger=logging.getLogger(__name__))
    handler.begin_collection()
    manifest = await handler.download_artifacts(
        ArtifactEnvironment(), tmp_path, source_artifacts_dir="/logs/artifacts")
    assert any(e.source == "/workspace" and e.status == "failed" for e in manifest.entries)
    with pytest.raises(RuntimeError, match="/workspace"):
        await handler.upload_artifacts(None, tmp_path, source_artifacts_dir="/logs/artifacts",
                                       target_artifacts_dir="/logs/artifacts")
