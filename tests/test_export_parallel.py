import json
import threading

import pytest
from typer.testing import CliRunner

from legion import cli, export


def test_fetch_overlaps_and_preserves_order(tmp_path, monkeypatch):
    barrier = threading.Barrier(2, timeout=10)

    class Bucket:
        prefix = '*'

        def __init__(self, url, token=None):
            pass

        def runs(self, pattern):
            return ['first', 'second']

        def fetch(self, name, cache):
            barrier.wait()
            return export.Source(name)

    monkeypatch.setattr(export, 'Bucket', Bucket)
    assert [s.name for s in export.fetch('hf://buckets/ns/b/*', tmp_path, workers=2)] == [
        'first', 'second']


def test_export_concurrent_order_and_scrubbing(tmp_path, monkeypatch):
    barrier = threading.Barrier(2, timeout=10)
    second_finished = threading.Event()
    original = export.export_run
    secret = 'secret-value-123456'

    def run(source, out, secrets):
        barrier.wait()
        if source.name == 'first':
            assert second_finished.wait(10)
        result = original(source, out, secrets)
        if source.name == 'second':
            second_finished.set()
        return result

    monkeypatch.setattr(export, 'export_run', run)
    sources = [export.Source(name, spec={'types': {'lead': {'harbor': {'team': secret}}}})
               for name in ('first', 'second')]
    out = tmp_path / 'out'
    rows = export.export(sources, out, export.Secrets([secret], shell=False), workers=2)
    assert [r['run'] for r in rows] == ['first', 'second']
    assert [json.loads(line)['run'] for line in (out / 'index.jsonl').read_text().splitlines()] == [
        'first', 'second']
    for path in out.rglob('*'):
        if path.is_file():
            assert secret.encode() not in path.read_bytes()


def test_duplicate_names_and_worker_validation(tmp_path):
    sources = [export.Source('same'), export.Source('same')]
    with pytest.raises(ValueError, match='two runs make the same job'):
        export.export(sources, tmp_path / 'out', export.Secrets(shell=False))
    assert not (tmp_path / 'out').exists()
    with pytest.raises(ValueError, match='workers'):
        export.export([], tmp_path / 'out', export.Secrets(shell=False), workers=0)
    result = CliRunner().invoke(cli.app, ['export', 'missing', '--out', str(tmp_path / 'out'),
                                          '--workers', '0'])
    assert result.exit_code != 0 and '0' in result.output


def test_error_cancels_pending_work(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    ready = threading.Barrier(3, timeout=10)
    release = threading.Event()
    submitted = threading.Event()
    cancelled = threading.Event()
    results = []

    class Pool(ThreadPoolExecutor):
        def submit(self, fn, item):
            future = super().submit(fn, item)
            results.append(future)
            if item == 9:
                submitted.set()
            return future

        def shutdown(self, wait=True, *, cancel_futures=False):
            assert cancel_futures
            # Unblock the running tasks only after shutdown has cancelled the queue.
            def unblock():
                while not any(f.cancelled() for f in results):
                    cancelled.wait(0.001)
                release.set()
            helper = threading.Thread(target=unblock)
            helper.start()
            super().shutdown(wait=wait, cancel_futures=cancel_futures)
            helper.join(10)

    def work(i):
        if i < 2:
            ready.wait()
            assert submitted.wait(10)
            if i == 1:
                raise ValueError('failure')
        assert release.wait(10)
        return i

    monkeypatch.setattr(export, 'ThreadPoolExecutor', Pool)
    def execute():
        with pytest.raises(ValueError, match='failure'):
            export.parallel_map(work, list(range(10)), workers=2)

    thread = threading.Thread(target=execute)
    thread.start()
    ready.wait()
    thread.join(10)
    assert not thread.is_alive()
    assert any(f.cancelled() for f in results)


def test_cli_redacts_parallel_failure(tmp_path, monkeypatch):
    secret = 'secret-value-123456'
    env = tmp_path / 'secrets.env'
    env.write_text(f'KEY={secret}\n')

    def fail(*args, **kwargs):
        raise ValueError(f'failed {secret}')

    monkeypatch.setattr(export, 'export', fail)
    run = tmp_path / 'run'
    run.mkdir()
    (run / 'rows.jsonl').write_text('')
    result = CliRunner().invoke(cli.app, ['export', str(run), '--out', str(tmp_path / 'out'),
                                          '--secrets', str(env)])
    assert result.exit_code != 0 and secret not in result.output
    assert '[redacted]' in result.output


def test_job_name_cannot_leak_secrets(tmp_path):
    secret = 'secret-value-123456'
    with pytest.raises(ValueError, match='job name contains a secret'):
        export.export([export.Source('run', axes={'arm': secret})], tmp_path / 'out',
                      export.Secrets([secret], shell=False))
    assert all(secret not in str(path) for path in (tmp_path / 'out').rglob('*'))
