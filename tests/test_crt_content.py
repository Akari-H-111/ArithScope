import unittest
from importlib.util import find_spec

if find_spec("numpy"):
    import numpy as np
    from research.crt_content.replay import compare, coarse


@unittest.skipUnless(find_spec("numpy"), "requires numpy")
class ContentTests(unittest.TestCase):
    def test_constant_and_extreme(self):
        q = np.zeros((2,128))
        q[1,0] = 1.03
        k = np.zeros((2,128))
        k[:,0] = [-80,80]
        v = np.zeros_like(k)
        v[:,0] = [1,-1]
        data = compare(q,k,v,4,True)
        self.assertEqual(data["chosen"][0],0)
        self.assertTrue((data["chosen"] <= data["center"]).all())
        fixed = compare(q,k, np.ones_like(v),4,True)
        self.assertLess(fixed["chosen_error"].max(),1e-12)

    def test_round_nearest_even(self):
        q = np.array([0,1+1/32,1+3/32,-1-3/32,2**-20])
        np.testing.assert_array_equal(coarse(q,4),[0,1,1.125,-1.125,2**-20])

    def test_spread(self):
        rng = np.random.default_rng(166)
        for n in (1,19,257):
            rows = compare(rng.normal(size=(7,128)), rng.normal(size=(n,128)),
                           rng.normal(size=(n,128)), 4, True)
            self.assertTrue((rows["projected"] <= rows["diameter"] + 1e-12).all())
            self.assertTrue((rows["chosen_error"] <= rows["chosen"] + 1e-12).all())
