"""Independent integer checks of the mixed-order maps and image counts."""
import json
from itertools import product
from math import gcd, lcm

from arithscope.arith import euler_phi, ramanujan_sum
from experiments.integer_basis import compile_basis
from research.integer_evidence.verify_smith import CONTROLS, PRIMES, convolution, smith_valuations


def matrices(u):
    basis = compile_basis((u,), mode="path")
    return ([dict(basis.encode(t)) for t in range(u)], [dict(basis.decode(u, t)) for t in range(u)])


def check():
    banks = list(CONTROLS) + [tuple(i+1 for i, b in enumerate(bits) if b)
                              for bits in product((0, 1), repeat=8) if any(bits)]
    pairs = set()
    total = 0
    for bank in banks:
        rows, _, _ = convolution(bank)
        for p in PRIMES:
            groups = {}
            for m in bank:
                u = m
                while u % p == 0:
                    u //= p
                groups.setdefault(u, []).append(m//u)
            pairs.update(product(groups, repeat=2))
            actual = smith_valuations(rows, p)
            towers = [(euler_phi(u), smith_valuations(convolution(levels)[0], p))
                      for u, levels in groups.items()]
            for s in range(1, max(actual)+2):
                lhs = sum(max(0, s-v) for v in actual)
                rhs = sum(n * sum(max(0, s-v) for v in vs) for n, vs in towers)
                if lhs != rhs:
                    raise ArithmeticError((bank, p, s))
                total += 1
    periods = sorted({u for u, _ in pairs})
    tables = {u: matrices(u) for u in periods}
    for u in periods:
        q, r = tables[u]
        for i, j in product(range(u), repeat=2):
            if sum(x*r[i].get(a, 0) for a,x in q[j].items()) != ramanujan_sum(u, i-j):
                raise ArithmeticError((u, i, j))
    for u, v in sorted(pairs):
        q, r = tables[u][0], tables[v][1]
        n = lcm(u, v)
        if gcd(n//u, n//v) != 1:
            raise ArithmeticError("bad period")
        block = [[0]*euler_phi(v) for _ in range(euler_phi(u))]
        for i in range(n):
            for a,x in q[i%u].items():
                for b,y in r[i%v].items():
                    block[a][b] += x*y
        if any(z != n*int(u == v and a == b) for a,row in enumerate(block) for b,z in enumerate(row)):
            raise ArithmeticError((u,v))
    return dict(banks=len(banks), primes=PRIMES, core_orders=periods,
                projector_pairs=len(pairs), image_counts=total)


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
