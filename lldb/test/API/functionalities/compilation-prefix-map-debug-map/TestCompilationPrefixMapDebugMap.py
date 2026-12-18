# TestCompilationPrefixMapDebugMap.py
#
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""
Test that, without a dSYM, LLDB remaps the source paths of each object file in
the debug map with the compilation-prefix-map.json closest to that object file.
"""

import os

import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestCompilationPrefixMapDebugMap(TestBase):
    NO_DEBUG_INFO_TESTCASE = True

    @skipUnlessDarwin
    def test_per_object_prefix_map(self):
        """
        a.c and b.c are both compiled with their source directory remapped to
        /fake/src, and each object file has its own compilation-prefix-map.json
        in a parent directory. a.out has no dSYM and no map next to it.
        Breakpoints set by the real path of either file must resolve, and their
        line entries must report the real paths.
        """
        self.build()
        exe = self.getBuildArtifact("a.out")
        self.assertFalse(os.path.exists(exe + ".dSYM"), "the test needs the debug map")

        log = self.getBuildArtifact("module.log")
        self.runCmd('log enable lldb module -f "%s"' % log)

        target = self.dbg.CreateTarget(exe)
        self.assertTrue(target, VALID_TARGET)

        for name in ["a", "b"]:
            path = os.path.join(self.getSourceDir(), name, name + ".c")
            line = line_number(path, "// break in " + name)
            bkpt = target.BreakpointCreateByLocation(path, line)
            self.assertEqual(bkpt.GetNumLocations(), 1, "breakpoint in " + path)
            line_entry = bkpt.GetLocationAtIndex(0).GetAddress().GetLineEntry()
            self.assertEqual(line_entry.GetFileSpec().fullpath, path)

        self.filecheck_log(log, __file__)


# CHECK-DAG: found compilation-prefix-map.json at {{.*}}/a/compilation-prefix-map.json
# CHECK-DAG: found compilation-prefix-map.json at {{.*}}/b/compilation-prefix-map.json
