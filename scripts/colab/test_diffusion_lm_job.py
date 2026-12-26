"""Checks the comparisons of the block diffusion card job without a card or a model.

Run: python3 scripts/colab/test_diffusion_lm_job.py
"""
import os
import tempfile
import unittest

JOB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diffusion_lm_job.py")


def load_job(folder):
    """The definitions of the job, without its main part."""
    with open(JOB) as file:
        source = file.read()
    source = source[:source.rindex("\ntry:\n    main()")]
    source = source.replace('JOB = "/content/job"', f"JOB = {folder!r}")
    names = {"__name__": "diffusion_lm_job"}
    exec(compile(source, JOB, "exec"), names)
    names["LOG"].close()
    return names


class Comparisons(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.job = load_job(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def test_tokens(self):
        compare = self.job["compare_tokens"]
        self.assertEqual(compare([1, 2], [1, 2])["status"], "EQUAL")
        self.assertEqual(compare(None, [1])["status"], "NOT COMPARED")
        short = compare([1], [1, 2])
        self.assertEqual((short["status"], short["first_diff"]), ("DIFFERS", 1))
        first = [[1, 0.9], [5, 0.05]]
        tie = compare([1, 3], [1, 2], [first, [[2, 0.41], [3, 0.40]]])
        self.assertEqual((tie["status"], tie["first_diff"]), ("NEAR TIE", 1))
        self.assertEqual(compare([1, 3], [1, 2], [first, [[2, 0.60], [3, 0.30]]])["status"], "DIFFERS")
        self.assertEqual(compare([1, 4], [1, 2], [first, [[2, 0.41], [3, 0.40]]])["status"], "DIFFERS")
        self.assertEqual(compare([1, 3], [1, 2])["status"], "DIFFERS")
        # equal probabilities: the order of the two best tokens says nothing
        self.assertEqual(compare([1, 3], [1, 2], [first, [[3, 0.48], [2, 0.48]]])["status"], "NEAR TIE")

    def test_traces(self):
        difference = self.job["first_trace_difference"]
        self.assertIsNone(difference([[0, [1, 2], [0.5, 0.5]]], [[[1, 2], [0.5, 0.5]]]))
        tie = difference([[0, [1, 3], [0.5, 0.41]]], [[[1, 2], [0.5, 0.40]]])
        self.assertEqual((tie["pass"], tie["near_tie"], tie["rows"][0]["position"]), (0, True, 1))
        # two tokens cannot both have 0.9 in one distribution: that is an error, not a tie
        self.assertFalse(difference([[0, [3], [0.9]]], [[[2], [0.9]]])["near_tie"])
        self.assertFalse(difference([], [[[2], [0.9]]])["near_tie"])


if __name__ == "__main__":
    unittest.main()
