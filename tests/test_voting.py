import pytest

from legion.voting import canonical, vote_at, vote_score


def test_canonical_and_full_pool_conflicts():
    assert {canonical(x) for x in ('0.5', '1/2', r'\frac{1}{2}', r'$\boxed{0.5}$')} == {'1/2'}
    assert canonical('1 2') != canonical('12')
    with pytest.raises(ValueError, match='inconsistent'):
        vote_at([('42', True), ('$42$', False)], 1)


@pytest.mark.parametrize(('answer', 'expected'), [
    (r'-\frac{1}{2}', '-1/2'), (r'-\frac{-1}{2}', '1/2'),
    (r'\frac{ 1 }{ 2 }', '1/2'), ('.5', '1/2'),
    ('1 / 2', '1/2'), (r'\boxed{42}.', '42'), (r'$\boxed{0.5}$.', '1/2'),
    (r'\boxed{1} + \boxed{2}', r'\boxed{1} + \boxed{2}'),
    ('$1$ and $2$', '$1$ and $2$'),
])
def test_math_canonicalization(answer, expected):
    assert canonical(answer) == expected


def test_majority_ties_abstentions_and_sampling():
    assert vote_score([('yes', True), ('yes', True), ('no', False)]) == 1
    assert vote_score([('yes', True), ('no', False)]) == .5
    assert vote_score([(None, False), (None, False)]) == 0
    votes = [('yes', True)] * 8 + [('no', False)] * 8
    assert vote_at(votes, 8, seed=12) == vote_at(votes, 8, seed=12)
    assert vote_at(votes[:4], 2) == 1
    for size, draws in [(0, 2000), (17, 2000), (True, 2000), (2, True), (2, 1999)]:
        with pytest.raises(ValueError):
            vote_at(votes, size, draws=draws)
