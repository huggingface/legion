"""Protect separate verification from failed transfers of existing directories."""

from harbor.trial.artifact_handler import ArtifactHandler


class CheckedArtifacts(ArtifactHandler):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.failed_directories = []

    def begin_collection(self):
        super().begin_collection()
        self.failed_directories = []

    async def _download_artifact(self, *, source_env, artifacts_dir, artifact, convention_source):
        entry = await super()._download_artifact(
            source_env=source_env, artifacts_dir=artifacts_dir, artifact=artifact,
            convention_source=convention_source)
        if entry.status == "failed" and entry.type == "directory":
            try:
                exists = await source_env.service_is_dir(artifact.source, service=artifact.service, user="root")
            except Exception:  # an inaccessible source cannot safely be passed to the verifier
                exists = True
            if exists:
                self.failed_directories.append((artifact.source, artifact.service))
        return entry

    async def upload_artifacts(self, *args, **kwargs):
        if self.failed_directories:
            raise RuntimeError(f"Cannot verify: artifact directory transfer failed: {self.failed_directories}")
        await super().upload_artifacts(*args, **kwargs)


def check_trial_artifacts(trial):
    """Install the handler before a Trial runs, retaining Harbor's configured artifacts."""
    handler = trial._artifact_handler
    trial._artifact_handler = CheckedArtifacts(artifacts=handler.artifacts, logger=handler.logger)
