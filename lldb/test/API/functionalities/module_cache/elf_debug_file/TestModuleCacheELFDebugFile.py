"""
A stripped ELF executable's local symbols are in its separate debug file, which
LLDB finds through .gnu_debuglink. The Bloom filter that a session caches with
the debug file has those symbols, and one cached without the debug file isn't
used when the debug file is there.
"""

import gc
import json
import os
import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil


class ModuleCacheELFDebugFileTestCase(TestBase):
    NO_DEBUG_INFO_TESTCASE = True
    SHARED_BUILD_TESTCASE = False

    def setUp(self):
        TestBase.setUp(self)
        self.cache_dir = os.path.join(self.getBuildDir(), "lldb-module-cache")
        self.runCmd('settings set symbols.lldb-index-cache.path "%s"' % self.cache_dir)
        self.debug_file = self.getBuildArtifact("a.out.debug")

    def new_target(self):
        """Returns a target with a new a.out module."""
        if self.dbg.GetNumTargets():
            # Nothing may keep the module alive, or the target would reuse it.
            self.dbg.DeleteTarget(self.dbg.GetTargetAtIndex(0))
            gc.collect()
            lldb.SBDebugger.MemoryPressureDetected()
            self.assertEqual(lldb.SBModule.GetNumberAllocatedModules(), 0)
        return self.createTestTarget(load_dependent_modules=False)

    def get_a_out_stats(self):
        return_obj = lldb.SBCommandReturnObject()
        self.ci.HandleCommand("statistics dump", return_obj, False)
        for module in json.loads(return_obj.GetOutput())["modules"]:
            if module["path"].endswith("a.out"):
                return module
        self.fail("a.out is not in the statistics")

    def find_local_function(self, target):
        """Returns the file addresses of local_function's symbols."""
        return [
            s.GetSymbol().GetStartAddress().GetFileAddress()
            for s in target.FindSymbols("local_function")
        ]

    @skipUnlessPlatform(["linux"])
    def test(self):
        # Not in setUp(), which runs before the decorators can skip the test.
        self.build()
        target = self.new_target()
        addresses = self.find_local_function(target)
        self.assertEqual(len(addresses), 1)
        self.assertNotIn("symbolTableDeferredLoad", self.get_a_out_stats())

        # The next session defers loading the symbols, and the Bloom filter has
        # local_function.
        target = self.new_target()
        self.assertEqual(target.FindSymbols("no_such_function").GetSize(), 0)
        self.assertFalse(self.get_a_out_stats()["symbolTableDeferredLoad"]["loaded"])
        self.assertEqual(self.find_local_function(target), addresses)
        deferred_load = self.get_a_out_stats()["symbolTableDeferredLoad"]
        self.assertTrue(deferred_load["loaded"])
        self.assertEqual(deferred_load["matchedName"], "local_function")

        # Without the debug file, there is no local_function, and the Bloom
        # filter cached for that doesn't rule it out once the debug file is back.
        os.rename(self.debug_file, self.debug_file + ".hidden")
        target = self.new_target()
        self.assertEqual(self.find_local_function(target), [])
        target = self.new_target()
        self.assertEqual(self.find_local_function(target), [])
        os.rename(self.debug_file + ".hidden", self.debug_file)
        target = self.new_target()
        self.assertEqual(self.find_local_function(target), addresses)
