"""Run python -BS -m research.grid_memory.audit."""
import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import lcm

from arithscope.arith import euler_phi
from experiments.integer_basis import compile_basis
from experiments.modular_evidence import smith_profile
from experiments.robust_moments import RobustMoments, radius
from experiments.softmax_spectrum import balanced_minimax
from research.integer_evidence.verify_smith import convolution, smith_valuations


def grid():
    orders = tuple(range(1, 17))
    basis = compile_basis(orders)
    period = lcm(*orders)
    counts = Counter(len(basis.encode(t)) for t in range(period))
    theoretical = sum(Q(euler_phi(d), max(m for m in orders if m % d == 0)) for d in orders)
    if sum(k * v for k, v in counts.items()) != period * theoretical or basis.mean_writes != theoretical:
        raise ArithmeticError("grid mismatch")
    return dict(period=period, width=basis.width, mean=str(theoretical), write_distribution=dict(sorted(counts.items())))


def tower(p, flags):
    weights = [int(flags[0])]
    for a, live in enumerate(flags[1:]):
        factor = p**a if live else 0
        weights = [x for d in weights for x in [d, factor if d == 0 else factor*p] + [factor*p]*(p-2)]
    return sorted(x for x in weights if x)


def smith():
    checks = 0
    for p, depth in ((2, 6), (3, 4), (5, 2), (7, 2)):
        for flags in product((False, True), repeat=depth+1):
            orders = [p**i for i, b in enumerate(flags) if b]
            if not orders:
                continue
            rows, _, _ = convolution(tuple(orders))
            diag = tower(p, flags)
            if diag != [p**e for e in smith_valuations(rows, p)] or diag != [p**e for e in smith_profile(orders,p)]:
                raise ArithmeticError((p, flags))
            checks += 1
    return checks


def content():
    # F = 2 per matching prime. Each class has a nominal integer key and residual +/-1.
    fit = balanced_minimax((2, 3, 5), 1, 2)
    nominal = (-2, 1, 3)
    rows = [(i, i%3, Q(i%7-3,3)) for i in range(7)]
    stream = RobustMoments(fit.ramanujan(), fit.error, len(nominal))
    for t, label, v in rows:
        stream.append(t, v, label=label)
    result = []
    for q in (-2, -1, 0, 1, 2):
        boxes = [sorted((Q(2)**(q*(k-1)), Q(2)**(q*(k+1)))) for k in nominal]
        pred, bound = stream.read(8, boxes)
        f = [2**sum((8-t)%p == 0 for p in fit.primes) for t, _, _ in rows]
        worst = Q()
        for signs in product((0, 1), repeat=len(rows)):
            mass = [f[i]*boxes[c][signs[i]] for i, (_,c,_) in enumerate(rows)]
            exact = sum(w*r[2] for w,r in zip(mass,rows,strict=True))/sum(mass)
            worst = max(worst, abs(exact-pred))
        if worst > bound:
            raise ArithmeticError("content bound")
        result.append(dict(query=q, endpoint_error=str(worst), bound=str(bound)))
    return result


def collision():
    # Positions 0,1,2,3 with a parity sketch and a positive omitted interaction.
    rows = []
    for delta in (Q(0), Q(1,10), Q(1,2), Q(99,100)):
        streams = [RobustMoments({1: Q(4,3), 2: Q(0)}, Q(1,3), 1) for _ in range(2)]
        signs = (1, 1, -1, -1)
        weights = [(2 if s > 0 else 1) * (1+delta*s) for s in signs]
        for t,s in enumerate(signs):
            for a,v in zip(streams,(s,-s),strict=True):
                a.append(t,v)
        if streams[0].state.snapshot() != streams[1].state.snapshot():
            raise ArithmeticError("collision")
        actual = sum(s*w for s,w in zip(signs,weights,strict=True))/sum(weights)
        if actual != radius(Q(1,3),delta) or any(a.read(0, [(1-delta,1+delta)]) != (0, actual) for a in streams):
            raise ArithmeticError("sharpness")
        rows.append([str(delta), str(actual)])
    return rows


if __name__ == "__main__":
    print(json.dumps(dict(grid=grid(), prime_banks=smith(), query_sweep=content(),
                          sharp_pairs=collision()), indent=2))
