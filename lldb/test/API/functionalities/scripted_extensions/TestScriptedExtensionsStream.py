"""Test scripted extension callbacks with file-backed SBStream outputs."""

import os

import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestScriptedExtensionsStream(TestBase):
    NO_DEBUG_INFO_TESTCASE = True

    def test_scripted_hook_redirected_stream(self):
        """A scripted hook can redirect the stream passed by LLDB to a file."""
        self.build()
        script_path = os.path.join(self.getSourceDir(), "stream_redirect_hook.py")
        self.runCmd("command script import " + script_path)
        output_path = self.getBuildArtifact("output.txt")
        self.runCmd(
            "target hook add -P stream_redirect_hook.RedirectStreamHook "
            "-k path -v " + output_path
        )
        self.assertTrue(
            self.dbg.CreateTarget(self.getBuildArtifact("a.out")), VALID_TARGET
        )
        with open(output_path) as output_file:
            self.assertEqual(output_file.read(), "module loaded\n")
