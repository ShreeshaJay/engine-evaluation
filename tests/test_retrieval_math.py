import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from retrieval_math import exact_topk, fuse, recall_at_k


class RetrievalMathTests(unittest.TestCase):
    def test_exact_boundary_ties_independent_of_sharding(self):
        ids = ["z", "a", "b", "c"]
        v = np.asarray([[1,0], [1,0], [1,0], [0,1]], np.float32)
        q = np.asarray([[1,0]], np.float32)
        whole = exact_topk([(ids, v)], q, 2)
        split = exact_topk([(ids[:1],v[:1]), (ids[1:],v[1:])], q, 2)
        self.assertEqual(whole, [[("a", 1.), ("b", 1.)]])
        self.assertEqual(whole, split)
        self.assertEqual(exact_topk([(ids,v)],q,10,{"c"}), [[("c",0.)]])
        self.assertIsNone(recall_at_k([], []))

    def test_fusion_missing_constant_and_negative_scores(self):
        a, b = [("a", -4), ("b", -5)], [("b", 0), ("c", 0)]
        self.assertEqual(fuse([a,b],"linear",.5), [("a",.5),("b",0.),("c",0.)])
        self.assertEqual(fuse([a,b],"rrf")[0][0], "b")
        self.assertEqual(fuse([[],b],"linear",1.), [])
        self.assertEqual([d for d,s in fuse([a,b],"linear",0.)], ['b','c'])
        with self.assertRaises(ValueError):
            fuse([[('a',1),('a',2)],[]])


if __name__ == "__main__":
    unittest.main()
