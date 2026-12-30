"""Synthetic fixtures only. Run python -m unittest discover -s examples."""

from io import StringIO
import unittest

from check_tones import check_markers, expected_codes


def rows(flags):
    return StringIO("other,tone_is_oddball\ninstructions,\n" +
                    "".join(f"unused,{flag}\n" for flag in flags))


class TestTones(unittest.TestCase):
    def test_completed_run(self):
        codes = expected_codes(rows([False, True, 0, 0, 0] * 20))
        self.assertEqual(codes, [41, 42, 41, 41, 41] * 20)
        check_markers(codes, StringIO("41\n42\n41\n41\n41\n" * 20))
        with self.assertRaisesRegex(ValueError, "Trial 2:"):
            check_markers(codes, StringIO("41\n41\n42\n41\n41\n" * 20))
        with self.assertRaisesRegex(ValueError, "got 99"):
            check_markers(codes, StringIO("41\n" * 99))

    def test_bad_rows(self):
        for chunk in ([1, 0, 0, 0, 0], [0, "?", 0, 0, 0], [0, 0, 0, 1]):
            with self.subTest(chunk=chunk), self.assertRaises(ValueError):
                expected_codes(rows(chunk * 20))
        # Still 80 regular and 20 oddball overall.
        with self.assertRaisesRegex(ValueError, "trials 1"):
            expected_codes(rows([0] * 5 + [0, 1, 1, 0, 0] + [0, 0, 0, 1, 0] * 18))
