import unittest
import numpy as np
from ast_destroyer_v2 import _periodic_segment_distance


def reference(start, delta, size):
    # Enumerate all lattice points in a bounding rectangle, plus one cell.
    end = start + delta
    lo = np.floor(np.minimum(start, end) / size).astype(int) - 1
    hi = np.ceil(np.maximum(start, end) / size).astype(int) + 1
    best = float('inf')
    for i in range(lo[0], hi[0] + 1):
        for j in range(lo[1], hi[1] + 1):
            r = start - np.array([i, j]) * size
            dd = float(delta @ delta)
            u = min(1., max(0., -float(r @ delta) / dd)) if dd else 0.
            best = min(best, float(np.linalg.norm(r + u * delta)))
    return best


class TestPeriodicGeometry(unittest.TestCase):
    def test_explicit_cases(self):
        size = np.array([1000., 800.])
        starts = np.array([[490,0],[0,390],[490,390],[10,20],[490,0],[490,0]])
        moves = np.array([[600,0],[0,500],[600,480],[0,0],[-100,0],[2600,0]])
        expected = [reference(a,b,size) for a,b in zip(starts,moves)]
        np.testing.assert_allclose(_periodic_segment_distance(starts,moves,size), expected, atol=1e-9)

    def test_random_reference(self):
        rng = np.random.default_rng(449)
        for size in [np.array([1000.,800.]),np.array([800.,600.]),np.array([100.,70.])]:
            starts = rng.uniform(-3,3,(2000,2))*size
            moves = rng.uniform(-2,2,(2000,2))*size
            expected = [reference(a,b,size) for a,b in zip(starts,moves)]
            actual = _periodic_segment_distance(starts.reshape(10,10,20,2),moves.reshape(10,10,20,2),size)
            np.testing.assert_allclose(actual.ravel(),expected,atol=1e-8)

if __name__ == '__main__':
    unittest.main(verbosity=2)
