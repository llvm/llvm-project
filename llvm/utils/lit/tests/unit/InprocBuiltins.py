# RUN: %{python} %s
# UNSUPPORTED: system-windows

import os
import stat
import tempfile
import unittest
from unittest import mock

from lit.InprocBuiltins import executeBuiltinRm
from lit.ShCommands import Command
from lit.ShellEnvironment import ShellEnvironment


class TestBuiltinRm(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.path = os.path.join(self.tmpdir.name, "file.txt")
        with open(self.path, "w"):
            pass
        os.chmod(self.path, stat.S_IRUSR)
        self.shenv = ShellEnvironment(self.tmpdir.name, dict(os.environ))

    def rm(self, *args):
        return executeBuiltinRm(Command(["rm", *args], []), self.shenv)

    # Removing a file only needs write permission on its directory. 'rm -f'
    # must not depend on chmod, which fails for a file owned by another user,
    # e.g. one written by a test that ran under sudo.
    def test_force_removes_read_only_file_without_chmod(self):
        with mock.patch(
            "os.chmod", side_effect=PermissionError(1, "Operation not permitted")
        ) as chmod:
            result = self.rm("-f", self.path)
        self.assertEqual(result.exitCode, 0, result.stderr)
        self.assertFalse(os.path.exists(self.path))
        chmod.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
