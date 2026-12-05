# RUN: %{python} %s

"""Unit tests for lit.Test.Result."""

import unittest

import lit.Test as Test


class TestResult(unittest.TestCase):
    def test_default_test_updater_outputs_not_shared(self):
        first = Test.Result(Test.PASS)
        second = Test.Result(Test.PASS)

        self.assertEqual(first.test_updater_outputs, [])
        self.assertEqual(second.test_updater_outputs, [])
        self.assertIsNot(first.test_updater_outputs, second.test_updater_outputs)

        first.test_updater_outputs.append("updated")
        self.assertEqual(second.test_updater_outputs, [])


if __name__ == "__main__":
    unittest.main()
