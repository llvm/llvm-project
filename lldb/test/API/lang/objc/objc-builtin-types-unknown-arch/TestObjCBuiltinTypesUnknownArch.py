"""
Test that LLDB doesn't crash when it parses the Objective-C 'id' typedef from a
module for which clang has no TargetInfo (and therefore no builtin types).
"""

import lldb
from lldbsuite.test.lldbtest import *


class TestObjCBuiltinTypesUnknownArch(TestBase):
    NO_DEBUG_INFO_TESTCASE = True

    def test(self):
        exe = self.getBuildArtifact("unknown-arch.o")
        self.yaml2obj("unknown-arch.yaml", exe)
        target = self.dbg.CreateTarget(exe)
        self.assertTrue(target, VALID_TARGET)
        # This shouldn't crash. Without builtin types the typedef can't be
        # created, so we currently don't find any type.
        t = target.FindFirstType("id")
        self.assertFalse(t.IsValid())
