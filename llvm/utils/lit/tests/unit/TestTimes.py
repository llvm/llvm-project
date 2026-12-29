# RUN: %{python} %s

"""Unit tests for lit.TestTimes."""

import os
import platform
import tempfile
import unittest
from unittest import mock

import lit.LitConfig
import lit.Test
import lit.TestingConfig
import lit.TestTimes


def make_lit_config():
    return lit.LitConfig.LitConfig(
        progname="lit",
        path=[],
        diagnostic_level="note",
        useValgrind=False,
        valgrindLeakCheck=False,
        valgrindArgs=[],
        noExecute=False,
        debug=False,
        isWindows=(platform.system() == "Windows"),
        order="smart",
        params={},
    )


def make_tests(exec_root, lit_config, count, prefix="test", elapsed=0.01):
    test_config = lit.TestingConfig.TestingConfig.fromdefaults(lit_config)
    suite = lit.Test.TestSuite("s", exec_root, exec_root, test_config, lit_config)
    suite.test_times = None
    tests = []
    for i in range(count):
        t = lit.Test.Test(suite, [f"{prefix}_{i:04d}.txt"], test_config)
        t.setResult(lit.Test.Result(lit.Test.PASS, elapsed=elapsed))
        tests.append(t)
    return suite, tests


class _InterceptingFile:
    """Thin proxy around a temp file that runs a hook inside write()."""

    def __init__(self, wrapped, on_write):
        self._wrapped = wrapped
        self._on_write = on_write
        self._writes = 0

    def __getattr__(self, name):
        return getattr(self._wrapped, name)

    def __enter__(self):
        self._wrapped.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        return self._wrapped.__exit__(exc_type, exc, tb)

    def write(self, data):
        result = self._wrapped.write(data)
        self._writes += 1
        self._on_write(self._writes)
        return result


class TestTestTimes(unittest.TestCase):
    def test_reader_sees_complete_file_during_write(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = make_lit_config()
            _, old_tests = make_tests(tmpdir, cfg, 50, prefix="old", elapsed=0.25)
            lit.TestTimes.record_test_times(old_tests, cfg)

            _, new_tests = make_tests(tmpdir, cfg, 50, prefix="new", elapsed=0.50)
            reader_cfg = make_lit_config()
            reader_suite, _ = make_tests(tmpdir, reader_cfg, 0)
            observed = []

            def on_write(write_count):
                if write_count == 1:
                    observed.append(
                        lit.TestTimes.read_test_times(reader_suite, reader_cfg)
                    )

            real_ntf = tempfile.NamedTemporaryFile

            def wrapped_ntf(*args, **kwargs):
                return _InterceptingFile(real_ntf(*args, **kwargs), on_write)

            with mock.patch("tempfile.NamedTemporaryFile", side_effect=wrapped_ntf):
                lit.TestTimes.record_test_times(new_tests, cfg)

            self.assertEqual(len(observed), 1)
            self.assertEqual(len(observed[0]), 50)
            self.assertTrue(all(k.startswith("old_") for k in observed[0]))

            final_times = lit.TestTimes.read_test_times(reader_suite, reader_cfg)
            self.assertEqual(len(final_times), 100)
            self.assertEqual(os.listdir(tmpdir), [".lit_test_times.txt"])

    def test_write_failure_preserves_existing_file_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = make_lit_config()
            warnings = []
            cfg.warning = warnings.append
            suite, old_tests = make_tests(tmpdir, cfg, 5, prefix="old", elapsed=0.25)
            lit.TestTimes.record_test_times(old_tests, cfg)

            _, new_tests = make_tests(tmpdir, cfg, 5, prefix="new", elapsed=0.50)

            def fail_on_second_write(write_count):
                if write_count == 2:
                    raise OSError("disk full")

            real_ntf = tempfile.NamedTemporaryFile

            def wrapped_ntf(*args, **kwargs):
                return _InterceptingFile(
                    real_ntf(*args, **kwargs), fail_on_second_write
                )

            with mock.patch("tempfile.NamedTemporaryFile", side_effect=wrapped_ntf):
                lit.TestTimes.record_test_times(new_tests, cfg)

            self.assertEqual(len(warnings), 1)
            self.assertIn("Could not save test time:", warnings[0])
            self.assertEqual(os.listdir(tmpdir), [".lit_test_times.txt"])
            times = lit.TestTimes.read_test_times(suite, cfg)
            self.assertEqual(len(times), 5)
            self.assertTrue(all(k.startswith("old_") for k in times))

    def test_replace_failure_preserves_existing_file_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = make_lit_config()
            warnings = []
            cfg.warning = warnings.append
            suite, old_tests = make_tests(tmpdir, cfg, 3, prefix="old", elapsed=0.25)
            lit.TestTimes.record_test_times(old_tests, cfg)

            _, new_tests = make_tests(tmpdir, cfg, 3, prefix="new", elapsed=0.50)
            with mock.patch("os.replace", side_effect=PermissionError("file in use")):
                lit.TestTimes.record_test_times(new_tests, cfg)

            self.assertEqual(len(warnings), 1)
            self.assertIn("Could not save test time:", warnings[0])
            self.assertEqual(os.listdir(tmpdir), [".lit_test_times.txt"])
            times = lit.TestTimes.read_test_times(suite, cfg)
            self.assertEqual(len(times), 3)
            self.assertTrue(all(k.startswith("old_") for k in times))


if __name__ == "__main__":
    unittest.main()
