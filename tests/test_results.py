"""legion.results on run directories written by hand (docs/results.md): the evidence edge cases
a tiny run cannot produce on demand. The tiny runs in test_runs.py cover a real local and Slurm
run end to end."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from typer.testing import CliRunner

from legion import cli, comparison, evidence, results
from legion.cli import app
from legion.results import Outcome

SPEC = """\
name: r
model: m
task:
  repo: ns/t
  selector: x
compute: slurm
environment:
  backend: podman
naming: consecutive-id
agents:
  count: 2
inference:
  api_key_env: ${KEY_ENV:-INFERENCE_TOKEN}
"""
DONE = {"verifier_result": {"rewards": {"reward": 1.0}}}


def write(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc if isinstance(doc, str) else json.dumps(doc))


def slurm_run(root: Path, trials: dict[str, dict] | None = None) -> Path:
    """A Slurm run dir of swarm `r`: its spec, and one Trial per agent (`DONE` by default)."""
    write(root / "experiment" / "spec.yaml", SPEC)
    for agent, doc in (trials or {"agent-001": DONE, "agent-002": DONE}).items():
        write(root / "results/r" / agent / "trials" / f"r-{agent}-t1" / "result.json", doc)
    return root


def record(folder: Path, worker: str, n: int, agents: list[str], exit: str | None) -> None:
    write(folder / worker / f"{n:032x}.json", {
        "worker": worker, "job_id": str(n), "started_at": f"2026-11-27T10:0{n}:00+00:00",
        "exit": exit, "agents": agents})


def test_spec_errors_never_quote_secrets(tmp_path):
    """A spec check whose message quotes its input (a resolved ${VAR}) is reported by its place
    and kind only, through the API and the CLI."""
    run = slurm_run(tmp_path / "run")
    write(run / "run.env", "KEY_ENV=hf-not-a-name-but-a-token-1234\n")
    r = results.load(run)
    assert r.reasons[0] == "spec: inference.api_key_env: value_error", r.reasons
    out = CliRunner().invoke(cli.app, ["results", str(run)])
    assert out.exit_code == 0 and "api_key_env: value_error" in out.output, out.output
    assert "token-1234" not in r.model_dump_json() + out.output


@pytest.mark.parametrize("step_error, outcome", [
    ("VerifierTimeoutError", Outcome.TIMEOUT), ("RuntimeError", Outcome.HARNESS_ERROR)])
def test_a_failed_step_is_not_completed(tmp_path, step_error, outcome):
    """A multi-step Trial whose later step failed keeps the first step's finite reward and no
    top-level exception: still not a completed result."""
    steps = {**DONE, "step_results": [{"exception_info": None},
                                      {"exception_info": {"exception_type": step_error}}]}
    r = results.load(slurm_run(tmp_path, {"agent-001": DONE, "agent-002": steps}))
    trial = r.agent("agent-002").trials[0]
    assert (trial.outcome, trial.exception_type, trial.reward) == (outcome, step_error, 1.0)
    assert (r.agent("agent-002").outcome, r.agent("agent-002").reward) == (outcome, None)
    assert r.outcome is outcome and r.agent("agent-001").outcome is Outcome.COMPLETED


def test_a_failed_submission_is_not_a_replacement(tmp_path):
    """The controller writes a launch env file before sbatch, also for a submission sbatch
    refused; the records say which launches ran."""
    run = slurm_run(tmp_path)
    for n in (1, 2):  # a refused sbatch, then the job that ran
        write(run / "launch" / f"w0-{n:032x}.env", "WORKER_ID=w0\n")
    record(run / "results/r/_workers", "w0", 2, ["agent-001", "agent-002"], "drained")
    r = results.load(run)
    assert (r.outcome, r.reasons) == (Outcome.COMPLETED, [])
    assert [i.job_id for i in r.workers[0].incarnations] == ["2"]


def test_a_crash_before_an_agent_arrived_is_not_its_own(tmp_path):
    """A local worker that crashed, was relaunched and then took a new agent: the relaunched
    agent is worker_replaced, the new one completed (the records say where each ran)."""
    local_bundle(tmp_path, [(1, ["a"], None), (2, ["a", "b"], "drained")])  # 1: killed
    r = results.load(tmp_path)  # the folder holding the bundle
    assert {a.name: (a.outcome, a.reward) for a in r.agents} == {
        "a": (Outcome.WORKER_REPLACED, 1.0), "b": (Outcome.COMPLETED, 1.0)}
    assert r.reasons == ["a: worker_replaced, worker w0"]


def test_a_worker_without_records_keeps_its_launch_evidence(tmp_path):
    """Records are trusted per worker: one worker's record does not hide another worker's two
    launches when that worker's record writes failed."""
    run = slurm_run(tmp_path)
    write(run / "launch" / f"w0-{1:032x}.env", "WORKER_ID=w0\n")
    record(run / "results/r/_workers", "w0", 1, ["agent-001", "agent-002"], "drained")
    for n in (2, 3):
        write(run / "launch" / f"w1-{n:032x}.env", "WORKER_ID=w1\n")
    r = results.load(run)
    assert (r.outcome, r.reasons) == (
        Outcome.WORKER_REPLACED, ["worker w1: worker_replaced (2 launches), agents unknown"])
    assert [(w.id, len(w.incarnations)) for w in r.workers] == [("w0", 1), ("w1", 2)]


def local_bundle(root: Path, records: list[tuple[int, list[str], str | None]],
                 workers: dict[str, int] | None = None, a_on: str = "w0") -> Path:
    """A local run: agents a (on `a_on`) and b on worker w0, `workers` (id: crashes; w0 crashed
    once by default), w0's `records`, and a completed Trial each."""
    bundle = root / ".legion" / "r-20261127-100000"
    write(bundle / "run.json", {
        "swarm": "r", "started_at": "2026-11-27T10:00:00+00:00",
        "ended_at": "2026-11-27T11:00:00+00:00", "stop_reason": "idle",
        "spec": {"types": {"agent": {"replicas": 2, "harbor": {"config": {"task": {}}}}}},
        "agents": [{"name": "a", "worker": a_on}, {"name": "b", "worker": "w0"}],
        "workers": [{"id": w, "crashes": n} for w, n in (workers or {"w0": 1}).items()]})
    harbor = bundle / "agents" / "_harbor"
    for n, agents, exit in records:
        record(harbor / "_workers", "w0", n, agents, exit)
    for agent in ("a", "b"):
        write(harbor / agent / "trials" / f"r-{agent}-t1" / "result.json", DONE)
    return bundle


def test_a_failed_assignment_record_falls_back_to_the_worker(tmp_path):
    """run.json places b on w0, whose records never name it (the write at its assignment
    failed): b is judged on all of w0's history (a crash, an unclosed record)."""
    local_bundle(tmp_path, [(1, ["a"], None), (2, ["a"], "drained")])
    r = results.load(tmp_path)
    assert {a.name: a.outcome for a in r.agents} == {
        "a": Outcome.WORKER_REPLACED, "b": Outcome.WORKER_REPLACED}


def test_a_placement_without_records_still_counts(tmp_path):
    """a ran on w0 (its record) and is placed on w1 (run.json), which left no record: two
    workers, so its Trial names were reused there."""
    local_bundle(tmp_path, [(1, ["a", "b"], "drained")], workers={"w0": 0, "w1": 0}, a_on="w1")
    r = results.load(tmp_path)
    assert {a.name: (a.workers, a.outcome) for a in r.agents} == {
        "a": (["w0", "w1"], Outcome.WORKER_REPLACED), "b": (["w0"], Outcome.COMPLETED)}


@pytest.mark.parametrize("launches", [0, 3])
@pytest.mark.parametrize("exit, outcome", [("preempted", Outcome.PREEMPTED),
                                           ("drained", Outcome.WORKER_REPLACED)])
def test_a_malformed_record_keeps_its_valid_siblings(tmp_path, launches, exit, outcome):
    """An unreadable incarnation record is a launch nothing is known about: the worker's valid
    records still count (a preemption stays preempted), and with it the worker launched twice.
    Its launch files fill in a launch no record shows (the third). Loading never fails on it."""
    run = slurm_run(tmp_path)
    record(run / "results/r/_workers", "w0", 1, ["agent-001", "agent-002"], exit)
    write(run / "results/r/_workers/w0" / f"{2:032x}.json", {"agents": None})
    for n in range(1, launches + 1):  # the two records' launches, and one without a record
        write(run / "launch" / f"w0-{n:032x}.env", "WORKER_ID=w0\n")
    r = results.load(run)
    assert r.outcome is outcome and {a.outcome for a in r.agents} == {outcome}
    assert [(i.id[-1], i.exit, i.recorded) for i in r.workers[0].incarnations] == [
        ("1", exit, True), ("2", None, False), *([("3", None, False)] if launches else [])]


@pytest.mark.parametrize("receipt, outcome, why", [
    ({"phase": "setup_failed", "note": "legion init failed: bucket"}, Outcome.HARNESS_ERROR,
     "attempt.json: setup_failed (legion init failed: bucket)"),
    ({"phase": "preparing"}, Outcome.UNKNOWN, "attempt.json: preparing")])
def test_an_attempt_with_only_its_receipt(tmp_path, receipt, outcome, why):
    """A sweep attempt that stopped before staging its experiment has only attempt.json: it
    loads, with the receipt's IDs and outcome, and no spec error."""
    run = tmp_path / "sweep-ab12-cell-r1"
    write(run / "attempt.json", receipt | {"run_id": "sweep-ab12-cell", "attempt": 1})
    r = results.load(run)
    assert (r.run_id, r.attempt_id, r.attempt) == ("sweep-ab12-cell", run.name, 1)
    assert (r.outcome, r.reasons) == (outcome, [why, "no agents"])


def test_bare_trial_names_order_by_number(tmp_path):
    """Trial folders named tN (as legion sweep's checks read them) order by N: t10 is after t2."""
    run = slurm_run(tmp_path)
    write(run / "results/r/agent-001/trials/t2/result.json",
          {"exception_info": {"exception_type": "RuntimeError"}})
    write(run / "results/r/agent-001/trials/t10/result.json", DONE)
    r = results.load(run)
    assert [t.name for t in r.agent("agent-001").trials] == ["r-agent-001-t1", "t2", "t10"]
    assert r.outcome is Outcome.COMPLETED


def test_one_local_bundle_wins_over_a_run_dir_layout(tmp_path):
    """A folder with one local bundle is that run, also when it holds experiment/ (a local
    `legion init` dir) or an empty results/."""
    bundle = tmp_path / ".legion" / "r-20261127-100000"
    write(bundle / "run.json", {"swarm": "r", "spec": {"types": {}}, "agents": []})
    write(tmp_path / "experiment" / "spec.yaml", SPEC)
    (tmp_path / "results").mkdir()
    r = results.load(tmp_path)
    assert (r.compute, r.root, r.attempt_id) == ("local", bundle, bundle.name)


def test_the_results_command_needs_no_controller(tmp_path, monkeypatch):
    """An archived run has no controller host file: `legion results` reads it under --run and
    LEGION_RUN_DIR too."""
    run = slurm_run(tmp_path / "archive")
    for argv in (["--run", str(run), "results", str(run)], ["results", str(run)]):
        monkeypatch.setenv("LEGION_RUN_DIR", str(run))
        out = CliRunner().invoke(cli.app, argv)
        assert out.exit_code == 0, out.output
        assert json.loads(out.output)["outcome"] == "completed"


def test_files_named_like_a_run_layout_are_not_a_run(tmp_path):
    """A plain file called `results` or `experiment`, or a folder called attempt.json, is no
    Slurm run directory or sweep attempt."""
    write(tmp_path / "results", "x")
    write(tmp_path / "experiment", "x")
    (tmp_path / "attempt.json").mkdir()
    with pytest.raises(ValueError, match="not a local run bundle"):
        results.load(tmp_path)


# --------------------------------------------------------------------------- majority vote


def team(root: Path, answers: list[tuple[float | None, str | None]], task: str = "ns/t-1",
         answer_file: str = "verifier/grade.json") -> Path:
    """A Slurm run whose agent-00N has a Trial with reward answers[N-1][0] (None: no verifier
    result) and the answer answers[N-1][1] (None: none recorded), as the math verifiers write it."""
    write(root / "experiment" / "spec.yaml", SPEC.replace("count: 2", f"count: {len(answers)}"))
    for n, (reward, answer) in enumerate(answers, 1):
        trial = root / "results/r" / f"agent-{n:03d}" / "trials" / f"r-agent-{n:03d}-t1"
        doc = {"task_name": task, "verifier_result": None if reward is None else {
            "rewards": {"reward": reward}}}
        write(trial / "result.json", doc)
        if answer is not None:
            write(trial / answer_file, {"passed": reward == 1, "submission": answer}
                  if answer_file.endswith(".json") else answer)
    return root


@pytest.mark.parametrize("answers, score, groups", [
    ([(1, "42"), (0, "41"), (0, " 4 1\n"), (0, "7")], 0.0, {"<correct>": 1, "41": 2, "7": 1}),
    ([(1, "42"), (1, "\\frac{84}{2}"), (0, "41"), (0, "7")], 1.0,  # correct answers: one group
     {"<correct>": 2, "41": 1, "7": 1}),
    ([(1, "42"), (1, "42"), (0, "41"), (0, "41")], 0.5, {"<correct>": 2, "41": 2}),
    ([(1, "42"), (0, "41"), (0, "7")], 1 / 3, {"<correct>": 1, "41": 1, "7": 1}),
    ([(0, "1"), (0, "2"), (0, "2"), (0, "3")], 0.0, {"1": 1, "2": 2, "3": 1}),  # all wrong
    ([(1, "42"), (0, ""), (0, None), (0, "  \n")], 1.0, {"<correct>": 1}),  # no answer: no vote
    ([(0, ""), (0, None)], 0.0, {}),  # no vote cast
    ([(1, "42"), (0, "<correct>"), (0, "< correct >")], 0.0,  # not the correct group
     {"<correct>": 1, "<correct> (a wrong answer)": 2}),
])
def test_a_team_majority_vote(tmp_path, answers, score, groups):
    """maj@k as the aops-math-bench grader scored it: every correct answer is one group, wrong
    ones are grouped by their text without whitespace, a tie scores the chance of picking right."""
    s = results.majority_vote([team(tmp_path, answers)])
    [vote] = s.votes
    assert (vote.task, vote.k, vote.score, vote.groups) == ("ns/t-1", len(answers), score, groups)
    assert vote.accuracy == sum(r == 1 for r, _ in answers) / len(answers)
    assert (s.scored, s.maj_at_k, s.k, vote.outcome) == (1, score, len(answers), Outcome.COMPLETED)
    assert (s.k_counts, vote.reason) == ({len(answers): 1}, None)


def test_a_fractional_reward_is_correct_from_the_threshold(tmp_path):
    run = team(tmp_path, [(0.5, "42"), (0.5, "42"), (0.25, "7")])
    assert results.majority_vote([run]).votes[0].groups == {"42": 2, "7": 1}
    vote = results.majority_vote([run], threshold=0.5).votes[0]
    assert (vote.score, vote.groups, vote.accuracy) == (1.0, {"<correct>": 2, "7": 1}, 2 / 3)


def test_solo_seeds_vote_by_task(tmp_path):
    """by="task" pools the given runs' agents per Harbor task (k solo seeds); by="run" keeps a
    vote per run. A task with a voter that did not complete is not scored."""
    seeds = [team(tmp_path / f"s{n}", [a]) for n, a in enumerate([(0, "7"), (1, "42"), (0, "7")])]
    other = [team(tmp_path / "o0", [(1, "1")], task="ns/t-2"),
             team(tmp_path / "o1", [(None, None)], task="ns/t-2")]  # no verifier result
    s = results.majority_vote(seeds + other, by="task")
    assert [(v.task, v.k, v.score, v.groups) for v in s.votes] == [
        ("ns/t-1", 3, 0.0, {"7": 2, "<correct>": 1}), ("ns/t-2", 2, None, {"<correct>": 1})]
    assert s.votes[1].outcome is Outcome.UNKNOWN and s.votes[1].votes[1].correct is None
    assert s.votes[1].reason == "1 of 2 voters did not complete"
    assert (s.scored, s.unscored, s.maj_at_k, s.accuracy) == (1, 1, 0.0, 1 / 3)
    per_run = results.majority_vote(seeds, by="run")
    assert [(v.runs, v.score) for v in per_run.votes] == [(["s0"], 0.0), (["s1"], 1.0), (["s2"], 0.0)]
    with pytest.raises(ValueError, match="by"):
        results.majority_vote(seeds, by="seed")


def test_the_answer_source_is_configurable(tmp_path):
    """The default falls back to the task's /app/answer.txt artifact; a source can be any file or
    JSON field in the Trial directory, and must stay inside it."""
    run = team(tmp_path, [(1, "42"), (0, "7"), (0, "7")], answer_file="artifacts/app/answer.txt")
    assert results.majority_vote([run]).votes[0].groups == {"<correct>": 1, "7": 2}
    trial = run / "results/r/agent-002/trials/r-agent-002-t1"
    write(trial / "verifier/judgment.json", {"final": {"answer": 8}})
    vote = results.majority_vote([run], answer=["verifier/judgment.json:final.answer",
                                                "artifacts/app/answer.txt"]).votes[0]
    assert [v.answer for v in vote.votes] == ["42", "8", "7"] and vote.score == 1 / 3
    for bad in ("/app/answer.txt", "../x.txt", ""):
        with pytest.raises(ValueError, match="inside the Trial"):
            results.majority_vote([run], answer=bad)


def test_the_results_command_votes(tmp_path):
    runs = [str(team(tmp_path / f"s{n}", [(n % 2, str(n % 2))])) for n in range(3)]
    out = CliRunner().invoke(cli.app, ["results", *runs, "--vote", "task", "--threshold", "1"])
    assert out.exit_code == 0, out.output
    s = json.loads(out.output)
    assert (s["by"], s["k"], s["k_counts"], s["maj_at_k"], s["votes"][0]["groups"]) == (
        "task", 3, {"3": 1}, 0.0, {"0": 2, "<correct>": 1})
    out = CliRunner().invoke(cli.app, ["results", *runs, "--vote", "task", "--k", "4"])
    assert out.exit_code == 0, out.output
    s = json.loads(out.output)
    assert (s["k"], s["scored"], s["unscored"], s["maj_at_k"]) == (4, 0, 1, None)
    assert s["votes"][0]["reason"] == "3 voters, fewer than k=4"
    out = CliRunner().invoke(cli.app, ["results", *runs])
    assert out.exit_code == 0 and len(json.loads(out.output)) == 3, out.output
    for flag in (["--answer", "a.txt"], ["--threshold", "0.5"], ["--k", "3"]):
        out = CliRunner().invoke(cli.app, ["results", runs[0], *flag])
        assert out.exit_code == 1 and "need --vote" in out.output, flag
    out = CliRunner().invoke(cli.app, ["results", runs[0], "--vote", "task", "--k", "0"])
    assert out.exit_code == 1 and "k: at least 1" in out.output


def seeds(root: Path, tasks: dict[str, list[tuple[float, str]]]) -> list[Path]:
    """One solo run per seed and task: tasks[task][n] is seed n's reward and answer."""
    return [team(root / f"{task.replace('/', '-')}-s{n}", [a], task=task)
            for task, answers in tasks.items() for n, a in enumerate(answers)]


def test_a_short_vote_is_mixed_in_unless_k_is_given(tmp_path):
    """Without k, a task with 2 of its 3 seeds is maj@2 and averages in, and the summary shows
    the mix; with k, it is unscored with its reason."""
    runs = seeds(tmp_path, {"ns/a": [(1, "1"), (1, "1"), (0, "2")],
                            "ns/b": [(0, "2"), (0, "2"), (1, "1")],
                            "ns/c": [(1, "1"), (1, "1")]})  # a seed missing
    s = results.majority_vote(runs, by="task")
    assert [(v.task, v.k, v.score) for v in s.votes] == [("ns/a", 3, 1.0), ("ns/b", 3, 0.0),
                                                         ("ns/c", 2, 1.0)]
    assert (s.k, s.k_counts, s.scored, s.unscored, s.maj_at_k) == (None, {3: 2, 2: 1}, 3, 0, 2 / 3)
    assert json.loads(s.model_dump_json())["k_counts"] == {"3": 2, "2": 1}
    s = results.majority_vote(runs, by="task", k=3)
    assert [(v.task, v.score, v.accuracy, v.reason) for v in s.votes] == [
        ("ns/a", 1.0, 2 / 3, None), ("ns/b", 0.0, 1 / 3, None),
        ("ns/c", None, None, "2 voters, fewer than k=3")]
    assert (s.k, s.k_counts, s.scored, s.unscored, s.maj_at_k) == (3, {3: 2}, 2, 1, 0.5)
    assert s.votes[2].groups == {"<correct>": 2}  # still shown


def test_a_vote_with_more_than_k_voters_is_unscored(tmp_path):
    """A team larger than k, or a task more runs share, is not trimmed to k: it is unscored."""
    run = team(tmp_path, [(1, "1"), (0, "2"), (0, "2")])
    s = results.majority_vote([run], k=2)
    assert (s.votes[0].score, s.votes[0].reason, s.unscored) == (
        None, "3 voters, more than k=2", 1)
    other = team(tmp_path / "other", [(1, "1"), (0, "2"), (0, "2")])
    s = results.majority_vote([run, other], by="task", k=3)
    assert (s.votes[0].k, s.votes[0].reason) == (6, "6 voters, more than k=3")
    with pytest.raises(ValueError, match="k: at least 1"):
        results.majority_vote([run], k=0)


def worker_replaced_unattributed(run: Path) -> None:
    for n in (1, 2):  # a worker without records that launched twice: its agents are unknown
        write(run / "launch" / f"w1-{n:032x}.env", "WORKER_ID=w1\n")


@pytest.mark.parametrize("damage, why", [
    (lambda run: write(run / "experiment/spec.yaml", SPEC.replace("count: 2", "count: 3")
                       .replace("consecutive-id", "words")),
     "2 of the 3 planned agents found"),
    (worker_replaced_unattributed, "worker w1: worker_replaced (2 launches), agents unknown"),
    (lambda run: write(run / "attempt.json", {"phase": "infrastructure_failure",
                                              "failure": "agent_execution_error"}),
     "attempt.json: infrastructure_failure, agent_execution_error"),
    (lambda run: write(run / "attempt.json", {"phase": "infrastructure_failure",
                                              "failure": "run_timeout"}),
     "attempt.json: infrastructure_failure, run_timeout"),  # the drain verified cut-short Trials
    (lambda run: write(run / "experiment/spec.yaml", "name: [r\n"), "spec: "),
])
def test_a_run_with_a_problem_of_its_own_is_not_scored(tmp_path, damage, why):
    """Every agent completed with a reward, but the run itself is not sound (a planned agent never
    ran, a worker whose agents are unknown was relaunched, its receipt records a failure, a run
    timeout included, its spec doesn't load): no vote it takes part in is scored, and broken runs
    never add up to k."""
    runs = [team(tmp_path / f"s{n}", [(1, "1"), (0, "2")]) for n in range(2)]
    for run in runs:
        damage(run)
    assert any(why in x for x in results.load(runs[0]).run_reasons)
    for by, k in (("run", None), ("task", 4)):  # two 2-agent runs: 4 voters
        s = results.majority_vote(runs, by=by, k=k)
        assert len(s.votes) == s.unscored == (2 if by == "run" else 1), s
        assert (s.scored, s.maj_at_k) == (0, None)
        for v in s.votes:
            assert all(f"{run}: " in v.reason for run in v.runs) and why in v.reason, v.reason


@pytest.mark.parametrize("change, why", [
    ({"ended_at": None}, "the run has not ended"),
    ({"stop_reason": "apply_failed"}, "the run stopped on an error (apply_failed)"),
    ({"stop_reason": "prompt_failed"}, "the run stopped on an error (prompt_failed)"),
    ({"workers": [{"id": "w0", "crashes": 0}, {"id": "w9", "crashes": 1}]},
     "worker w9: worker_replaced (0 launches, 1 crashes), agents unknown"),
])
def test_a_failed_local_run_and_a_run_without_agents_are_not_scored(tmp_path, change, why):
    """A local run that didn't end, failed to start (an earlier type may still have drained and
    verified), or had a crashed worker whose agents moved on unrecorded."""
    bundle = local_bundle(tmp_path / "local", [(1, ["a", "b"], "drained")], workers={"w0": 0})
    for agent in ("a", "b"):
        write(bundle / "agents/_harbor" / agent / "trials" / f"r-{agent}-t1/artifacts/app/answer.txt",
              "42")
    assert results.majority_vote([bundle]).votes[0].score == 1.0
    doc = json.loads((bundle / "run.json").read_text())
    write(bundle / "run.json", doc | change)
    [vote] = results.majority_vote([bundle]).votes
    assert (vote.score, vote.reason) == (None, f"{bundle.name}: {why}")
    empty = tmp_path / "sweep-cell-r1"
    write(empty / "attempt.json", {"phase": "setup_failed"})
    [vote] = results.majority_vote([empty]).votes
    assert vote.score is None and vote.reason.endswith("no agents"), vote.reason


def test_an_infrastructure_outcome_is_not_scored_whatever_its_reward(tmp_path):
    """An agent whose worker was relaunched keeps its Trial's reward of 1, but casts no vote."""
    run = team(tmp_path, [(1, "1"), (1, "1")])
    record(run / "results/r/_workers", "w0", 1, ["agent-001", "agent-002"], None)
    record(run / "results/r/_workers", "w0", 2, ["agent-001", "agent-002"], "drained")
    [vote] = results.majority_vote([run]).votes
    assert [(v.outcome, v.reward) for v in vote.votes] == [(Outcome.WORKER_REPLACED, 1.0)] * 2
    assert (vote.score, vote.reason) == (None, "2 of 2 voters did not complete")


def test_a_multi_reward_trial_without_a_reward_key_is_not_scored(tmp_path):
    run = team(tmp_path, [(1, "1"), (1, "1")])
    write(run / "results/r/agent-002/trials/r-agent-002-t1/result.json", {
        "task_name": "ns/t-1", "verifier_result": {"rewards": {"a": 1.0, "b": 0.0}}})
    [vote] = results.majority_vote([run]).votes
    assert vote.votes[1].outcome is Outcome.COMPLETED and vote.score is None
    assert vote.reason == "1 of 2 voters completed without a scalar reward (no rewards['reward'])"


def test_an_answer_never_leaves_the_trial_directory(tmp_path):
    """An agent can leave links in its artifacts (and Slurm keeps them): a source that resolves
    outside its Trial directory is never read, so no host file reaches the result."""
    secret = tmp_path / "run.env"
    write(secret, "HF_TOKEN=hf-secret-1234\n")
    run = team(tmp_path / "run", [(1, "42"), (0, "7"), (0, "7")])
    trials = [run / f"results/r/agent-00{n}/trials/r-agent-00{n}-t1" for n in (1, 2, 3)]
    (trials[1] / "artifacts/app").mkdir(parents=True)
    (trials[1] / "artifacts/app/answer.txt").symlink_to(secret)  # a file link
    (trials[2] / "artifacts").mkdir()
    (trials[2] / "artifacts/app").symlink_to(tmp_path)  # a folder link
    write(trials[0] / "artifacts/app/answer.txt", "42")
    s = results.majority_vote([run], answer=["artifacts/app/answer.txt",
                                             "artifacts/app/run.env"])
    assert [v.answer for v in s.votes[0].votes] == ["42", None, None]
    assert "secret" not in s.model_dump_json()


@pytest.mark.parametrize("answer", [None, " \n"])
def test_a_correct_voter_without_an_answer_is_not_scored(tmp_path, answer):
    """A correct voter with no answer means the answer sources miss this Trial layout: the vote
    is not scored (it would read as 0, or as pass@k)."""
    run = team(tmp_path, [(1, "42"), (1, answer), (0, "7")])
    [vote] = results.majority_vote([run]).votes
    assert (vote.score, vote.groups) == (None, {"<correct>": 2, "7": 1})
    assert vote.reason == ("1 of 3 voters are correct but have no answer: check the answer "
                           "sources (--answer)")


def test_a_failed_seed_still_votes_for_its_task(tmp_path):
    """A seed that left no result.json (or only an earlier Trial's) is pooled with its task's
    other seeds by its selector, so the task is unscored instead of a silent maj@2."""
    spec = SPEC.replace("count: 2", "count: 1").replace("selector: x", "selector: t-1")
    runs = [team(tmp_path / f"s{n}", [(1, "42")]) for n in range(2)]
    failed = tmp_path / "s2"
    write(failed / "experiment/spec.yaml", spec)
    (failed / "results/r/agent-001/trials/r-agent-001-t1").mkdir(parents=True)
    retried = tmp_path / "s3"
    write(retried / "experiment/spec.yaml", SPEC.replace("count: 2", "count: 1"))
    write(retried / "results/r/agent-001/trials/r-agent-001-t1/result.json",
          {"task_name": "ns/t-1", "exception_info": {"exception_type": "RuntimeError"}})
    (retried / "results/r/agent-001/trials/r-agent-001-t2").mkdir()
    for k in (None, 4):
        [vote] = results.majority_vote([*runs, failed, retried], by="task", k=k).votes
        assert (vote.task, vote.runs, vote.k) == ("ns/t-1", ["s0", "s1", "s2", "s3"], 4)
        assert vote.score is None and vote.reason == "2 of 4 voters did not complete"


def test_a_trial_less_agent_of_a_multi_task_run_keeps_its_own_task(tmp_path):
    """A list selector gives agent-00N the N-th task: an agent with no Trial is not put on
    another agent's task."""
    run = team(tmp_path, [(1, "42")], task="ns/a")
    write(run / "experiment/spec.yaml", SPEC.replace("selector: x", "selector: [a, b]"))
    s = results.majority_vote([run])
    assert [(v.task, v.k, v.score) for v in s.votes] == [("ns/a", 1, 1.0), ("b", 1, None)]


def test_runs_that_cannot_be_pooled(tmp_path):
    """Runs of one task name from another task revision or dataset, or with no task source, are
    not one vote; a run given twice is an error, also as one RunResult."""
    runs = [team(tmp_path / f"s{n}", [(1, "42")]) for n in range(2)]
    spec = runs[1] / "experiment/spec.yaml"
    base = (runs[0] / "experiment/spec.yaml").read_text()
    for extra in ("revision: abc123", "dataset: bench@2.0"):
        spec.write_text(base.replace("selector: x", f"selector: x\n  {extra}"))
        [vote] = results.majority_vote(runs, by="task").votes
        assert (vote.score, vote.reason) == (None, "the runs differ in task repo, dataset or revision")
    spec.write_text(base)
    loaded = [results.load(run) for run in runs]
    assert results.majority_vote(loaded, by="task").votes[0].score == 1.0
    loaded[1].task = {}  # a run that names no task source
    [vote] = results.majority_vote(loaded, by="task").votes
    assert (vote.score, vote.reason) == (None, "the runs differ in task repo, dataset or revision")
    r = results.load(runs[0])
    for given in ([runs[0], runs[0], runs[1]], [r, r], [runs[0], r]):
        with pytest.raises(ValueError, match="a run given twice"):
            results.majority_vote(given, by="task")


@pytest.mark.parametrize("kwargs, match", [
    ({"threshold": float("nan")}, "threshold"), ({"threshold": float("inf")}, "threshold"),
    ({"threshold": True}, "threshold"), ({"threshold": "1"}, "threshold"),
    ({"k": True}, "k: at least 1"), ({"k": 2.5}, "k: at least 1"),
    ({"answer": []}, "at least one source"), ({"answer": "verifier/grade.json:"}, "inside"),
    ({"answer": "verifier/grade.json:a..b"}, "inside"), ({"answer": ":a"}, "inside"),
])
def test_majority_vote_checks_its_inputs(tmp_path, kwargs, match):
    with pytest.raises(ValueError, match=match):
        results.majority_vote([team(tmp_path, [(1, "1")])], **kwargs)


def test_the_results_command_checks_vote_options(tmp_path):
    run = str(team(tmp_path, [(1, "42"), (0, "7")], answer_file="out.txt"))
    out = CliRunner().invoke(cli.app, ["results", run, "--vote", "run", "--answer", "out.txt"])
    assert out.exit_code == 0, out.output
    s = results.MajoritySummary.model_validate_json(out.output)
    assert (s.answer, s.votes[0].groups) == (["out.txt"], {"<correct>": 1, "7": 1})
    for argv, why in ((["--vote", "seed"], "by: 'run' or 'task'"),
                      (["--vote", "run", "--threshold", "nan"], "threshold: a finite number")):
        out = CliRunner().invoke(cli.app, ["results", run, *argv])
        assert out.exit_code == 1 and why in out.output, out.output


def test_a_run_saved_before_run_reasons_is_still_judged(tmp_path):
    """A RunResult from older saved JSON (no run_reasons) or built by hand: its other fields say
    what is wrong with the run."""
    run = team(tmp_path / "s0", [(1, "1"), (0, "2")])
    spec = run / "experiment/spec.yaml"
    spec.write_text(spec.read_text().replace("count: 2", "count: 4").replace("consecutive-id", "words"))
    doc = json.loads(results.load(run).model_dump_json())
    doc.pop("run_reasons")
    for saved, why in ((doc, "2 of the 4 planned agents found"),  # older JSON: its reasons
                       (doc | {"reasons": []}, "2 of the 4 planned agents found"),  # by hand
                       (doc | {"reasons": [], "planned_agents": None}, "the run is unknown")):
        [vote] = results.majority_vote([results.RunResult.model_validate(saved)]).votes
        assert (vote.score, vote.reason) == (None, f"s0: {why}")


def test_a_run_without_a_selector_keeps_its_one_task(tmp_path):
    """A run whose spec didn't load names no selector: an agent without a Trial still votes in the
    task its run's other agents ran, not a vote of its own."""
    run = team(tmp_path, [(1, "42"), (0, "7")])
    (run / "results/r/agent-002/trials/r-agent-002-t1/result.json").unlink()
    write(run / "experiment/spec.yaml", "name: [r\n")
    [vote] = results.majority_vote([run]).votes
    assert (vote.task, vote.k, vote.score) == ("ns/t-1", 2, None)


def test_the_run_directory_is_not_a_trial_directory(tmp_path):
    """A Trial whose directory resolves to the run's root (a linked Trial folder) reads nothing:
    the run's own files (run.env) are not a Trial's."""
    run = team(tmp_path, [(1, "42")])
    write(run / "run.env", "HF_TOKEN=hf-secret-1234\n")
    r = results.load(run)
    r.agents[0].trials[-1].result_path = Path("result.json")
    [vote] = results.majority_vote([r], answer="run.env").votes
    assert vote.votes[0].answer is None and "secret" not in vote.model_dump_json()


def test_token_accounting_rollovers_final_and_votes(tmp_path):
    bundle = local_bundle(tmp_path, [(1, ['a', 'b'], 'drained')], workers={'w0': 0})
    one = {'input': 10, 'output': 5, 'cache_read': 3, 'cache_write': 2, 'reasoning': 2}
    final = {'input': 4, 'output': 2, 'cache_read': 1, 'cache_write': 0, 'reasoning': 1}
    total = {k: one[k] + final[k] for k in one}
    def event(id, kind, timestamp, tokens, snapshot):
        return {'type': kind, 'data': {'type': 'custom', 'customType': kind, 'id': id,
                'timestamp': timestamp, 'data': {'tokens': {'m': tokens},
                                                 'total_tokens': {'m': snapshot}}}}
    first = event('one', 'turn_interrupted', '2026-01-01T00:00:01Z', one, one)
    last = event('final', 'turn_ended', '2026-01-01T00:00:02Z', final, total)
    last['data']['data']['reason'] = 'final'
    write(bundle / 'events/a.jsonl', '\n'.join(map(json.dumps, [first, last, first])) + '\n')
    write(bundle / 'events/b.jsonl', json.dumps(first) + '\n')
    harbor = {'agent_result': {'n_input_tokens': 15, 'n_output_tokens': 2, 'n_cache_tokens': 3}}
    write(bundle / 'agents/_harbor/a/trials/t2/result.json', {**DONE, **harbor})
    r = results.load(bundle)
    assert r.tokens.output == 12 and r.tokens.total_input == 35
    assert r.agent('a').tokens.reasoning == 3
    assert r.agent('a').trials[-1].tokens.input is None
    assert r.agent('a').trials[-1].tokens.total_input == 15
    for mode in ('run', 'task'):
        response = CliRunner().invoke(cli.app, ['results', str(bundle), '--vote', mode])
        assert response.exit_code == 0, response.output
        assert json.loads(response.output)['votes'][0]['output_tokens'] == 12
    response = CliRunner().invoke(cli.app, ['results', str(bundle)])
    assert json.loads(response.output)['tokens']['output'] == 12


def test_token_harbor_fallback_and_missing(tmp_path):
    usage = {'agent_result': {'n_input_tokens': 20, 'n_output_tokens': 5, 'n_cache_tokens': 8}}
    run = slurm_run(tmp_path, {'agent-001': {**DONE, **usage}, 'agent-002': DONE})
    write(run / 'results/r/agent-001/trials/t2/result.json', {**DONE, **usage})
    r = results.load(run)
    assert r.agent('agent-001').tokens.output == 10
    assert r.agent('agent-001').tokens.total_input == 40
    assert r.agent('agent-001').tokens.input is None
    assert r.tokens is None and r.agent('agent-002').tokens is None
    assert results.majority_vote([r]).votes[0].output_tokens is None


def test_removed_agents_contribute_without_voting(tmp_path):
    bundle = local_bundle(tmp_path, [(1, ['a', 'b'], 'drained')], workers={'w0': 0})
    doc = json.loads((bundle / 'run.json').read_text())
    usage = {'input': 1, 'output': 2, 'cache_read': 3, 'cache_write': 4, 'reasoning': 1}
    for agent in doc['agents']:
        agent['tokens'] = {'m': usage}
    doc['removed_agents'] = [{'name': 'child', 'tokens': {'m': usage}},
                             {'name': 'empty', 'tokens': {}}, {}]
    write(bundle / 'run.json', doc)
    r = results.load(bundle)
    assert [a.name for a in r.agents] == ['a', 'b']
    assert r.outcome is Outcome.COMPLETED and r.tokens.output == 6
    vote = results.majority_vote([r]).votes[0]
    assert vote.k == 2 and vote.output_tokens == 4


def test_missing_planned_agent_makes_run_and_vote_tokens_unknown(tmp_path):
    usage = {'agent_result': {'n_input_tokens': 20, 'n_output_tokens': 5, 'n_cache_tokens': 8}}
    run = slurm_run(tmp_path, {'agent-001': {**DONE, **usage}})
    spec = (run / 'experiment/spec.yaml').read_text().replace('naming: consecutive-id', 'naming: words')
    write(run / 'experiment/spec.yaml', spec)
    r = results.load(run)
    assert len(r.agents) == 1 and r.planned_agents == 2 and r.tokens is None
    assert results.majority_vote([r]).votes[0].output_tokens is None


def test_local_event_directory_symlink_is_not_read(tmp_path):
    bundle = local_bundle(tmp_path, [(1, ['a', 'b'], 'drained')], workers={'w0': 0})
    outside = tmp_path / 'outside'
    usage = {'input': 1, 'output': 2, 'cache_read': 0, 'cache_write': 0, 'reasoning': 0}
    write(outside / 'a.jsonl', json.dumps({'customType': 'turn_ended', 'data': {
        'total_tokens': {'m': usage}}}))
    (bundle / 'events').symlink_to(outside, target_is_directory=True)
    assert results.load(bundle).agent('a').tokens is None


def test_load_includes_recorded_derived_latency(tmp_path):
    root = local_bundle(tmp_path, [(1, ['a'], 'drained')], workers={'w0': 0})
    names = {agent.name for agent in results.load(root).agents}
    meta = root / 'latency.json'
    meta.write_text('{"latency_s": 2.5, "board": true}')
    assert results.load(root).latency_s is None
    (root / 'latency.jsonl').write_text(''.join(
        json.dumps({'format': 'legion-latency/1', 'agent': name, 'sources': {'s.jsonl': 1}}) + '\n'
        for name in sorted(names)))
    assert results.load(root).latency_s == 2.5
    meta.write_text('{"latency_s": 2.5, "board": true, "skipped": {"_selector": 1}, "missing_sessions": ["a"]}')
    assert results.load(root).latency_s is None
    meta.write_text('{"latency_s": 2.5, "board": true, "prefill_rate": 1, "decode_rate": 1}')
    assert results.load(root).latency_s is None
    meta.write_text('{"latency_s": 2.5, "board": true}')
    (root / 'run.json').write_text(json.dumps({
        **json.loads((root / 'run.json').read_text()), 'removed_agents': [{'name': 'removed'}],
    }))
    assert results.load(root).latency_s is None


def test_compare_export_summaries_and_cli(tmp_path):
    paths = []
    for arm, answer, seconds in [('solo', 0, 4), ('team', 1, 2)]:
        rows = [{'job': arm, 'task': 'task', 'trial': 't1', 'agent': 'a', 'reward': answer,
                 'tokens': {'output': 10, 'total_input': 5}, 'latency_complete': True,
                 'latency_s': seconds, 'axes': {}}]
        path = tmp_path / arm
        path.mkdir()
        (path / 'summary.json').write_text(json.dumps(evidence.summarize(rows)))
        paths.append(path)
    data = comparison.compare(paths, baseline='solo')
    assert data['arms']['team']['accuracy']['mean'] == 1
    assert data['pairwise'][0]['accuracy']['delta'] == 1
    assert data['pairwise'][0]['speedup']['mean'] == 2
    result = CliRunner().invoke(app, ['results', *map(str, paths), '--baseline', 'solo', '--json'])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)['pairwise'][0]['speedup']['mean'] == 2
    result = CliRunner().invoke(app, ['results', '--arm', f'base={paths[0]}', '--arm', f'candidate={paths[1]}'])
    assert result.exit_code == 0, result.output
    assert 'Accuracy (95% CI)' in result.output


def test_compare_fractional_reward_exports_and_cli(tmp_path):
    rows = []
    for arm, task, rewards in [('solo', 'x', [0.0]), ('solo', 'y', [.35]),
                               ('team', 'x', [.35, .85]), ('team', 'y', [1.0, 1.0]),
                               ('team', 'z', [.35])]:
        rows.extend({'job': f'{arm}-{task}', 'task': task, 'trial': 't1', 'agent': f'a{i}',
                     'reward': reward, 'axes': {'arm': arm}, 'new_prefill': 10,
                     'latency_complete': True, 'latency_s': 4 if arm == 'solo' else 2}
                    for i, reward in enumerate(rewards))
    index = tmp_path / 'index.jsonl'
    index.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    data = comparison.compare([index], baseline='solo', metric='reward')
    summary = tmp_path / 'summary.json'
    write(summary, evidence.summarize(rows, prefill_rate=1500, decode_rate=200))
    with_summary = comparison.compare([summary], baseline='solo', metric='reward')
    assert with_summary['rates'] == {'prefill_rate': 1500, 'decode_rate': 200}
    assert {**data, 'rates': with_summary['rates']} == with_summary
    assert comparison.compare([tmp_path], baseline='solo', metric='reward') == with_summary
    assert data['metric'] == 'reward'
    team = data['arms']['team']['reward']
    assert team['mean'] == pytest.approx(.65)
    assert team['ci95'] == pytest.approx([.35, 1.0])
    assert team['tasks'] == 3
    assert data['per_task'][0]['arms']['team']['reward'] == pytest.approx(.6)
    pair, = data['pairwise']
    assert pair['paired_tasks'] == 2 and pair['arm_only_tasks'] == 1
    assert pair['reward']['tasks'] == 2
    assert pair['reward']['delta'] == pytest.approx(.625)
    assert pair['reward']['se'] == pytest.approx(.025)
    assert pair['reward']['ci95'] == pytest.approx([.6, .65])
    assert pair['reward']['p_one_sided'] == pytest.approx(.5 - math.atan(25) / math.pi)
    assert pair['speedup']['mean'] == 2

    runner = CliRunner()
    args = ['results', str(summary), '--baseline', 'solo']
    result = runner.invoke(app, [*args, '--metric', 'reward', '--json'])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == with_summary
    result = runner.invoke(app, [*args, '--metric', 'reward'])
    assert result.exit_code == 0, result.output
    assert 'Reward (95% CI)' in result.output and 'Accuracy' not in result.output
    assert 'paired reward delta +0.625, p=0.0127' in result.output

    index.unlink()
    result = runner.invoke(app, [*args, '--metric', 'reward'])
    assert result.exit_code == 1 and 'requires the accompanying index.jsonl' in result.output
    default = runner.invoke(app, [*args, '--json'])
    explicit = runner.invoke(app, [*args, '--metric', 'accuracy', '--json'])
    assert default.exit_code == explicit.exit_code == 0
    assert default.output == explicit.output
    accuracy = json.loads(default.output)
    assert 'metric' not in accuracy and 'reward' not in accuracy['arms']['team']
    assert accuracy['arms']['team']['accuracy']['mean'] == pytest.approx(1 / 3)


def test_compare_standalone_reward_summary(tmp_path):
    rows = [{'job': 'one', 'task': 'x', 'agent': 'a', 'trial': 't1', 'reward': .35,
             'axes': {'arm': 'solo'}}]
    summary = tmp_path / 'summary.json'
    write(summary, evidence.summarize(rows, metric='reward'))

    runner = CliRunner()
    args = ['results', str(summary), '--json', '--metric']
    reward = runner.invoke(app, [*args, 'reward'])
    assert reward.exit_code == 0, reward.output
    data = json.loads(reward.output)
    assert data['metric'] == 'reward'
    assert data['arms']['solo']['reward'] == {'mean': .35, 'ci95': None, 'tasks': 1}
    accuracy = runner.invoke(app, [*args, 'accuracy'])
    assert accuracy.exit_code == 1
    assert '--metric accuracy requires the accompanying index.jsonl' in accuracy.output


def test_native_parallel_reward_compares_worker_latency_and_paired_counts(tmp_path):
    rows = []
    for task, seconds, straggler in [('x', 1, 12), ('y', 9, 1), ('z', 3, None)]:
        common = {'task': task, 'trial': 't1', 'new_prefill': 0, 'latency_complete': True}
        rows.append({**common, 'job': f'serial-{task}', 'mode': 'serial', 'agent': 'a',
                     'reward': .25, 'latency_s': seconds})
        rows.extend({**common, 'job': f'parallel-{task}', 'mode': 'parallel', 'planned_agents': 2,
                     'agent': agent, 'reward': reward, 'answer': answer,
                     'worker_latency_complete': straggler is not None,
                     'agent_latency_s': None if straggler is None else straggler / divisor,
                     'latency_s': 40, 'selector_configured': True, 'selector_called': True,
                     'selection': {'agent': 'a', 'trial': 't1'},
                     'selector_output_tokens': 3, 'selector_input_tokens': 5,
                     'tokens': {'output': 20, 'total_input': 10}}
                    for agent, reward, answer, divisor in [('a', 1, '4', 1), ('b', .25, 'x', 2)])
    index = tmp_path / 'index.jsonl'
    index.write_text(''.join(json.dumps(item) + '\n' for item in rows))
    summary = tmp_path / 'summary.json'
    write(summary, evidence.summarize(rows))
    accuracy = comparison.compare([tmp_path], baseline='serial')
    assert set(accuracy['arms']) == {'serial', 'S1', 'Vote@2', 'Pass@2', 'Select@2'}
    assert accuracy['arms']['Select@2']['latency_s']['mean'] == 40

    runner = CliRunner()
    args = ['results', str(summary), '--baseline', 'serial', '--metric', 'reward']
    result = runner.invoke(app, [*args, '--json'])
    assert result.exit_code == 0, result.output
    reward = json.loads(result.output)
    assert reward['metric'] == 'reward'
    assert set(reward['arms']) == {'serial', 'Parallel@2', 'S1', 'Select@2'}
    parallel = reward['arms']['Parallel@2']
    assert parallel['reward']['mean'] == pytest.approx(.625)
    assert parallel['latency_s']['mean'] == 6.5
    assert parallel['tokens'] == {'output_mean': 20, 'total_mean': 30}
    # The continuous-reward breakdown: the mean Trial at one Trial's cost and the selector's
    # chosen Trial (agent a, reward 1), each at its own clock and tokens.
    s1, chosen = (reward['arms'][a] for a in ('S1', 'Select@2'))
    assert (s1['kind'], chosen['kind']) == ('solo', 'select')
    assert s1['reward']['mean'] == pytest.approx(.625) and s1['tokens'] == {'output_mean': 10, 'total_mean': 15}
    assert s1['latency_s']['mean'] == pytest.approx((12 + 6 + 1 + .5) / 4)  # mean agent clock
    assert chosen['reward']['mean'] == 1 and chosen['latency_s']['mean'] == 40
    assert chosen['tokens'] == {'output_mean': 23, 'total_mean': 38}
    pair = next(p for p in reward['pairwise'] if (p['baseline'], p['arm']) == ('serial', 'Parallel@2'))
    assert pair['reward']['tasks'] == pair['paired_tasks'] == 3
    assert pair['latency']['tasks'] == pair['speedup']['tasks'] == 2
    assert pair['speedup']['mean'] == pytest.approx(10 / 13)

    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert 'Reward (95% CI)' in result.output
    assert 'paired tasks 3 (reward 3, latency 2, speedup 2)' in result.output
    assert 'speedup 0.77×' in result.output

    write(summary, evidence.summarize(evidence.load_paths([index]), metric='reward'))
    index.unlink()
    standalone = runner.invoke(app, [*args, '--json'])
    assert standalone.exit_code == 0, standalone.output
    assert json.loads(standalone.output) == reward


@pytest.mark.parametrize('race_first', [False, True])
def test_named_reward_export_mixing_ordinary_and_race_parallel_runs(tmp_path, race_first):
    """Ordinary and first-success parallel runs of one size share `Parallel@k`'s group in either
    row order, so a named reward export is one arm."""
    cohorts = []
    for job, race, task in [('plain', False, 'x'), ('race', True, 'y')]:
        cohorts.append([{'job': job, 'task': task, 'trial': 't1', 'agent': agent, 'reward': reward,
                         'mode': 'parallel', 'planned_agents': 2, 'stop_on_success': race,
                         'new_prefill': 0, 'latency_complete': True, 'latency_s': 5}
                        for agent, reward in [('a', .75), ('b', .25)]])
    rows = [r for cohort in (cohorts[::-1] if race_first else cohorts) for r in cohort]
    path = tmp_path / 'mixed'
    path.mkdir()
    (path / 'index.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    result = CliRunner().invoke(app, ['results', '--arm', f'mine={path}', '--metric', 'reward', '--json'])
    assert result.exit_code == 0, result.output
    arms = json.loads(result.output)['arms']
    assert set(arms) == {'mine Parallel@2', 'mine S1'}
    assert arms['mine Parallel@2']['reward'] == {'mean': .5, 'ci95': [.5, .5], 'tasks': 2}
    assert arms['mine S1']['reward']['tasks'] == 1  # the race cohort has no S1


def test_raw_run_reward_cli_and_option_errors(tmp_path):
    run = slurm_run(tmp_path, {agent: {**DONE, 'task_name': 'x', 'verifier_result': {'rewards': {'reward': reward}}}
                              for agent, reward in [('agent-001', .35), ('agent-002', .85)]})
    args = ['results', str(run)]
    runner = CliRunner()
    result = runner.invoke(app, [*args, '--metric', 'reward', '--json'])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data['arms'][run.name]['reward']['mean'] == pytest.approx(.6)
    result = runner.invoke(app, [*args, '--metric', 'reward', '--vote', 'run'])
    assert result.exit_code == 1 and '--metric reward is incompatible with --vote' in result.output
    result = runner.invoke(app, [*args, '--metric', 'reward', '--select', '2'])
    assert result.exit_code == 1 and '--select requires --selector-cache or --selector-spec' in result.output
    result = runner.invoke(app, [*args, '--metric', 'score'])
    assert result.exit_code == 2 and '--metric' in result.output


@pytest.mark.parametrize(('option', 'value'), [
    ('--selector-cache', 'cache.jsonl'), ('--selector-spec', 'spec.yaml'),
    ('--selector-draws', '2'), ('--selector-artifact', '/proof'), ('--selector-seed', '0'),
])
def test_reward_cli_rejects_selector_options_without_select(tmp_path, option, value):
    result = CliRunner().invoke(app, ['results', str(tmp_path), '--metric', 'reward', option, value])
    assert result.exit_code == 1
    assert 'selector options require --select' in result.output


def test_baseline_orientation_and_unmatched_tasks(tmp_path):
    rows = []
    for arm, task, reward, seconds in [('team', 'x', 1, 2), ('team', 'y', 1, 2), ('team', 'w', 1, 2),
                                       ('solo', 'x', 0, 4), ('solo', 'z', 0, 4)]:
        rows.append({'job': f'{arm}-{task}', 'task': task, 'trial': 't1', 'agent': 'a',
                     'reward': reward, 'latency_complete': True, 'latency_s': seconds,
                     'tokens': {'output': 5, 'total_input': 5}, 'axes': {'arm': arm}})
    summary = evidence.summarize(rows)
    (tmp_path / 'summary.json').write_text(json.dumps(summary))
    data = comparison.compare([tmp_path], baseline='team')
    pair = data['pairwise'][0]
    assert pair['baseline'] == 'team' and pair['arm'] == 'solo'
    assert pair['accuracy']['delta'] == -1 and pair['accuracy']['tasks'] == 1
    assert pair['latency']['delta'] == -2 and pair['speedup']['mean'] == .5
    assert (pair['paired_tasks'], pair['baseline_only_tasks'], pair['arm_only_tasks']) == (1, 2, 1)
    result = CliRunner().invoke(app, ['results', str(tmp_path), '--baseline', 'team'])
    assert result.exit_code == 0, result.output
    assert 'solo vs team: speedup 0.50' in result.output
    assert 'paired tasks 1' in result.output and 'unmatched solo 1, team 2' in result.output


@pytest.mark.parametrize('doc', [None, {}, [], [1], 'bad'])
def test_invalid_summary_is_rejected(tmp_path, doc):
    (tmp_path / 'index.jsonl').write_text(json.dumps(
        {'job': 'j', 'task': 'x', 'trial': 't', 'agent': 'a', 'reward': 1}) + '\n')
    (tmp_path / 'summary.json').write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='unknown summary format'):
        comparison.compare([tmp_path])  # even beside rows
    (tmp_path / 'summary.json').write_text(json.dumps({'metadata': {}, 'primary_metric': None}))
    assert comparison.compare([tmp_path])['arms']  # a tracked leaf's: its rows are read


def test_relative_export_paths_have_arm_names(tmp_path, monkeypatch):
    rows = [{'job': 'job', 'task': 'x', 'trial': 't', 'agent': 'a', 'reward': 1,
             'latency_complete': True, 'latency_s': 1}]
    (tmp_path / 'summary.json').write_text(json.dumps(evidence.summarize(rows)))
    (tmp_path / 'index.jsonl').write_text('')
    monkeypatch.chdir(tmp_path)
    for path in ('.', 'summary.json', 'index.jsonl'):
        data = comparison.compare([Path(path)])
        assert list(data['arms']) == [tmp_path.name]


@pytest.mark.parametrize('flags', [
    ['--arm', ' =x'], ['--arm', 'x=  '], ['--baseline', ''],
    ['--selector-draws', '2'], ['--selector-seed', '4'], ['--selector-artifact', '/proof'],
    ['--vote', '2', '--vote', '2'],
])
def test_comparison_rejects_invalid_options(tmp_path, flags):
    rows = [{'job': 'job', 'task': 'x', 'trial': 't', 'agent': 'a', 'reward': 1}]
    (tmp_path / 'summary.json').write_text(json.dumps(evidence.summarize(rows)))
    (tmp_path / 'index.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    result = CliRunner().invoke(app, ['results', str(tmp_path), *flags])
    assert result.exit_code != 0


def test_single_run_rejects_selection_flags_and_latency_symlink(tmp_path):
    root = local_bundle(tmp_path, [(1, ['a'], 'drained')], workers={'w0': 0})
    secret = tmp_path / 'outside.json'
    secret.write_text('{"latency_s": 42}')
    (root / 'latency.json').symlink_to(secret)
    assert results.load(root).latency_s is None
    for flags in (['--selector-draws', '2'], ['--selector-artifact', '/proof'], ['--baseline', '']):
        assert CliRunner().invoke(app, ['results', str(root), *flags]).exit_code != 0


def test_comparison_text_handles_speedup_overflow(tmp_path):
    rows = [{'job': arm, 'task': 'x', 'trial': 't', 'agent': 'a', 'reward': 1,
             'latency_complete': True, 'latency_s': seconds, 'axes': {'arm': arm}}
            for arm, seconds in [('large', 1e308), ('small', 1e-308)]]
    (tmp_path / 'summary.json').write_text(json.dumps(evidence.summarize(rows)))
    result = CliRunner().invoke(app, ['results', str(tmp_path), '--baseline', 'large'])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("subdir", ["", "runs"])
def test_results_comparison_json_includes_export_job_trajectories(tmp_path, subdir):
    rows = [{'job': 'job', 'task': 'task', 'trial': 't1', 'agent': 'a', 'reward': 0.5,
             'tokens': {'output': 10, 'total_input': 5}, 'latency_complete': True,
             'latency_s': 2, 'axes': {}}]
    skipped = dict(rows[0], job="skipped", selected=False)
    write(tmp_path / "index.jsonl", "".join(json.dumps(r) + "\n" for r in [*rows, skipped]))
    write(tmp_path / "summary.json", evidence.summarize(rows))
    trajectory = {"format": "legion-trajectory/1", "snapshots": [{"reward": 0.5}]}
    job = tmp_path / subdir / "job"
    write(job / "trajectory.json", trajectory)
    write(job.parent / "skipped" / "trajectory.json", trajectory)
    for path in (tmp_path, job):
        result = CliRunner().invoke(app, ["results", str(path), "--json"])
        assert result.exit_code == 0, result.output
        assert json.loads(result.output)["trajectories"] == [
            {"job": "job", "export": str(tmp_path), "trajectory": trajectory}]
