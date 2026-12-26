# RUN: env TZ=EST5 %{python} %s

import unittest

from lit import Test
from lit.reports import gen_resultdb_test_entry


class TestResultDB(unittest.TestCase):
    def test_start_time_is_utc(self):
        entry = gen_resultdb_test_entry(
            "test", 1704067200.125, 1.0, "", Test.PASS, True
        )
        self.assertEqual(entry["start_time"], "2024-01-01T00:00:00.125000Z")


if __name__ == "__main__":
    unittest.main()
