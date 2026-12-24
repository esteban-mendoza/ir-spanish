import unittest

import numpy as np

from evaluation.assembly_latency import assemble_candidate_lists, scope_name


class AssemblyLatencyTest(unittest.TestCase):
    def test_scope_name(self):
        self.assertEqual(scope_name(1), "one_index")
        self.assertEqual(scope_name(3), "three_indexes")

    def test_candidate_lists_keep_rows_and_drop_invalid_ids(self):
        scores = np.array([[0.9, 0.8, 0.7], [0.6, 0.5, 0.4]])
        indices = np.array([[2, -1, 0], [1, 2, -1]])
        result = [(scores, indices)]
        assembled = assemble_candidate_lists(result, ["doc-0", "doc-1", "doc-2"])
        self.assertEqual(
            assembled,
            [["doc-2", "doc-0"], ["doc-1", "doc-2"]],
        )


if __name__ == "__main__":
    unittest.main()
