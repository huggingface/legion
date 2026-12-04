import json

from tests.test_results import local_bundle


def row(job, task, answer, reward, tokens, latency):
    return {'_source': 'fixture', 'job': job, 'agent': 'a', 'trial': 't1', 'task': task,
            'answer': answer, 'reward': reward, 'tokens': {'output': tokens, 'total_input': 5},
            'latency_s': latency, '_new_prefill': 3}


def make_two_agent_bundle(root, *, answers=True):
    bundle = local_bundle(root, [(1, ['a', 'b'], 'drained')], workers={'w0': 0})
    for name in ('a', 'b'):
        trial = bundle / 'agents/_harbor' / name / 'trials' / f'r-{name}-t1'
        doc = {'task_name': 'task', 'verifier_result': {'rewards': {'reward': 1}},
               'agent_result': {'n_input_tokens': 5, 'n_output_tokens': 10}}
        (trial / 'result.json').write_text(json.dumps(doc))
        if answers:
            (trial / 'verifier').mkdir()
            (trial / 'verifier/grade.json').write_text(json.dumps({'submission': 'yes'}))
    return bundle
