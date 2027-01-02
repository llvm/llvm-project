"""
Test that the vdso, which lldb reads out of the process's memory, has its
symbol table and Bloom filter cached like a file's, and that the next session
defers loading its symbols until a lookup might find them.
"""

import json
import os
import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil


class ModuleCacheELFVDSOTestCase(TestBase):
    NO_DEBUG_INFO_TESTCASE = True
    SHARED_BUILD_TESTCASE = False

    def setUp(self):
        TestBase.setUp(self)
        self.cache_dir = os.path.join(self.getBuildDir(), "lldb-module-cache")
        self.runCmd('settings set symbols.lldb-index-cache.path "%s"' % self.cache_dir)

    def get_vdso(self, target):
        for module in target.module_iter():
            if module.GetFileSpec().GetFilename() == "[vdso]":
                return module
        self.skipTest("the process has no [vdso] module")

    def get_vdso_stats(self):
        return_obj = lldb.SBCommandReturnObject()
        self.ci.HandleCommand("statistics dump", return_obj, False)
        stats = json.loads(return_obj.GetOutput())
        modules = [m for m in stats["modules"] if m["path"].endswith("[vdso]")]
        self.assertEqual(len(modules), 1, [m["path"] for m in stats["modules"]])
        return modules[0]

    def get_vdso_cache_files(self):
        return sorted(name for name in os.listdir(self.cache_dir) if "[vdso]" in name)

    def find_symbol(self, target, name):
        """Return the file address of name in the vdso."""
        symbols = target.FindSymbols(name)
        vdso = self.get_vdso(target)
        addresses = [
            s.GetSymbol().GetStartAddress().GetFileAddress()
            for s in symbols
            if s.GetModule() == vdso
        ]
        self.assertEqual(len(addresses), 1, name)
        return addresses[0]

    @skipUnlessPlatform(["linux"])
    @skipIfRemote
    def test(self):
        # Not in setUp(), which runs before the decorators can skip the test.
        self.build()
        # First run:  the vdso's symbols are parsed, and its symbol table and
        # Bloom filter are cached.
        target, process, _, _ = lldbutil.run_to_name_breakpoint(self, "main")
        vdso = self.get_vdso(target)
        if not vdso.GetUUIDString():
            self.skipTest("the vdso has no build-id, so its symbols aren't cached")
        names = [
            s.GetName()
            for s in vdso.symbols
            if s.GetType() == lldb.eSymbolTypeCode and s.IsExternal() and s.GetName()
        ]
        self.assertTrue(names, "the vdso has no external functions")
        name = names[0]
        file_address = self.find_symbol(target, name)
        self.assertNotIn("symbolTableDeferredLoad", self.get_vdso_stats())
        process.Kill()
        self.dbg.DeleteTarget(target)
        cache_files = self.get_vdso_cache_files()
        self.assertTrue(any("-symtab-" in f for f in cache_files), cache_files)
        self.assertTrue(any("-bloomfilter-" in f for f in cache_files), cache_files)

        # Second run:  a name that the Bloom filter rules out leaves the symbols
        # deferred, and a name in the vdso loads them.
        target, process, _, _ = lldbutil.run_to_name_breakpoint(self, "main")
        deferred_load = self.get_vdso_stats()["symbolTableDeferredLoad"]
        self.assertFalse(deferred_load["loaded"])
        self.assertEqual(target.FindSymbols("no_such_function").GetSize(), 0)
        self.assertFalse(self.get_vdso_stats()["symbolTableDeferredLoad"]["loaded"])
        self.assertEqual(self.find_symbol(target, name), file_address)
        deferred_load = self.get_vdso_stats()["symbolTableDeferredLoad"]
        self.assertTrue(deferred_load["loaded"])
        self.assertEqual(deferred_load["matchedName"], name)
