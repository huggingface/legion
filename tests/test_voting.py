import pytest

from legion.voting import canonical, vote_at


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
