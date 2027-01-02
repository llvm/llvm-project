"""
Test that JITLoaderGDB loads a JIT object's symbols when it registers the
object, even when a Bloom filter deferred loading them.
"""

import json
import os
import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil


class ModuleCacheJITObjectTestCase(TestBase):
    NO_DEBUG_INFO_TESTCASE = True
    SHARED_BUILD_TESTCASE = False

    # The __text section's file offset in jit.yaml, where jit_function starts.
    TEXT_FILE_OFFSET = 0x200

    def setUp(self):
        TestBase.setUp(self)
        self.cache_dir = os.path.join(self.getBuildDir(), "lldb-module-cache")
        self.runCmd('settings set symbols.lldb-index-cache.path "%s"' % self.cache_dir)
        self.runCmd("settings set plugin.jit-loader.gdb.enable on")
        self.addTearDownHook(
            lambda: self.runCmd("settings set plugin.jit-loader.gdb.enable default")
        )
        self.jit_object = self.getBuildArtifact("jit.o")

    def run_to_registered(self):
        """Run the program until it has registered the JIT object."""
        target, process, _, _ = lldbutil.run_to_name_breakpoint(
            self,
            "registered",
            launch_info=self.launch_info_with_jit_object(),
        )
        return target, process

    def launch_info_with_jit_object(self):
        launch_info = lldb.SBLaunchInfo([self.jit_object])
        launch_info.SetWorkingDirectory(self.get_process_working_directory())
        # The JIT module's name has the address of the object in the program,
        # and the module's name is in its cache keys, so the second run only
        # finds the first run's cache files if the object is at the same
        # address both times.
        launch_info.SetLaunchFlags(
            launch_info.GetLaunchFlags() | lldb.eLaunchFlagDisableASLR
        )
        return launch_info

    def get_jit_module_stats(self):
        return_obj = lldb.SBCommandReturnObject()
        self.ci.HandleCommand("statistics dump", return_obj, False)
        stats = json.loads(return_obj.GetOutput())
        jit_modules = [m for m in stats["modules"] if "JIT(" in m["path"]]
        self.assertEqual(len(jit_modules), 1, [m["path"] for m in stats["modules"]])
        return jit_modules[0]

    def jit_cache_files(self):
        return [name for name in os.listdir(self.cache_dir) if "JIT(" in name]

    def check_jit_function(self, target):
        """Check that jit_function is at the start of the object's __text
        section, in the program's copy of the object."""
        jit_image = target.FindFirstGlobalVariable("jit_image")
        self.assertTrue(jit_image.IsValid())
        expected = jit_image.GetAddress().GetLoadAddress(target) + self.TEXT_FILE_OFFSET
        symbols = target.FindSymbols("jit_function")
        self.assertEqual(symbols.GetSize(), 1)
        address = symbols[0].GetSymbol().GetStartAddress()
        self.assertEqual(address.GetLoadAddress(target), expected)

    @skipIfWindows
    @skipIfRemote
    def test(self):
        # Not in setUp(), which runs before the decorators can skip the test.
        self.build()
        self.yaml2obj(os.path.join(self.getSourceDir(), "jit.yaml"), self.jit_object)
        # First run:  the JIT object's symbol table and Bloom filter are cached.
        target, process = self.run_to_registered()
        self.check_jit_function(target)
        jit_module_stats = self.get_jit_module_stats()
        self.assertNotIn("symbolTableDeferredLoad", jit_module_stats)
        jit_module_path = jit_module_stats["path"]
        process.Kill()
        self.dbg.DeleteTarget(target)
        self.assertTrue(
            any("bloomfilter" in name for name in self.jit_cache_files()),
            self.jit_cache_files(),
        )

        # Second run:  the Bloom filter defers loading the symbols, and
        # JITLoaderGDB loads them when it registers the object.  The lookup in
        # check_jit_function() would load them too, with another reason.
        target, process = self.run_to_registered()
        self.check_jit_function(target)
        if self.get_jit_module_stats()["path"] != jit_module_path:
            self.skipTest("ASLR can't be disabled, so the JIT object moved")
        deferred_load = self.get_jit_module_stats()["symbolTableDeferredLoad"]
        self.assertIn("ReadJITDescriptorImpl", deferred_load["reason"])
