import unittest
from fractions import Fraction as Q

from experiments.robust_moments import RobustMoments, radius
from research.grid_memory.audit import collision, content, tower


class GridMemoryTests(unittest.TestCase):
    def test_no_uncertainty_and_large_uncertainty(self):
        for e in (Q(0), Q(1, 7), Q(7, 8)):
            self.assertEqual(radius(e, 0), e)
            self.assertLess(radius(e, Q(9999, 10000)), 1)
            self.assertEqual(radius(e, Q(1, 3)), radius(Q(1, 3), e))
        for x in (-1, 1, Q(5, 3), 0.5):
            with self.assertRaises(ValueError):
                radius(0, x)

    def test_class_query_and_rejections(self):
        scan = RobustMoments({1: 1}, 0, 2)
        scan.append(0, 1, label=0)
        scan.append(1, -1, label=1)
        initial = scan.state.snapshot()
        self.assertEqual(scan.read(2, [(3, 3), (1, 1)]), (Q(1, 2), 0))
        self.assertEqual(scan.read(2, [(1, 1), (3, 3)]), (-Q(1, 2), 0))
        for intervals in ([(1, 0), (1, 2)], [(0, 1), (1, 2)], [(1, 1)]):
            with self.assertRaises(ValueError):
                scan.read(0, intervals)
        self.assertEqual(initial, scan.state.snapshot())

    def test_tight_pairs_and_queries(self):
        self.assertEqual(collision()[-1], ["99/100", "397/399"])
        self.assertEqual(len(content()), 5)

    def test_gaps(self):
        self.assertEqual(tower(2, (True, False, True)), [1, 2, 4])
        self.assertEqual(tower(3, (False, True, False)), [1, 3])
