import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_recording import lcs_length, score


class EvaluateRecordingTest(unittest.TestCase):
    def test_lcs_ignores_insertions_and_deletions(self):
        self.assertEqual(lcs_length("hello", "helo"), 4)
        self.assertEqual(lcs_length("abc", "xaybzc"), 3)
        self.assertEqual(lcs_length("abc", ""), 0)
        self.assertEqual(lcs_length("", "abc"), 0)

    def test_score_counts_each_kind_of_error(self):
        pressed = [(10000, "a"), (30000, "s"), (50000, "d")]
        output = [(10500, "a"), (30200, "w"), (80000, "k")]   # 對、認錯、多出來；d 漏掉
        r = score(pressed, output)
        self.assertEqual([r[k] for k in ("correct", "wrong", "missed", "extra", "lcs")], [1, 1, 1, 1, 1])

    def test_output_outside_35_ms_is_not_a_match(self):
        r = score([(44100, "a")], [(44100 + int(0.036 * 44100), "a")])
        self.assertEqual([r[k] for k in ("correct", "missed", "extra", "lcs")], [0, 1, 1, 1])

    def test_no_output(self):
        r = score([(100, "a")], [])
        self.assertEqual([r[k] for k in ("correct", "missed", "extra", "lcs")], [0, 1, 0, 0])


if __name__ == "__main__":
    unittest.main()
