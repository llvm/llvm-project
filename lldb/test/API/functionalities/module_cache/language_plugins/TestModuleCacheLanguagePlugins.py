"""
Test that LLDBs with different language plugins don't share symbol table cache
files.
"""

import glob
import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil
import os


@requireNotWasm("modules carry no build ID to cache on")
class ModuleCacheLanguagePluginsTestCase(TestBase):
    SHARED_BUILD_TESTCASE = False

    def get_module_cache_files(self, basename):
        module_file_glob = os.path.join(
            self.cache_dir, "llvmcache-*%s*-symtab-*" % (basename)
        )
        return glob.glob(module_file_glob)

    @no_debug_info_test
    @skipIfWindows
    def test(self):
        """
        Test that the symbol table cache file name depends on the enabled
        language plugins, which determine how symbol names are demangled and
        indexed, so that a symbol table cached by an LLDB with different
        language plugins isn't used.
        """
        self.cache_dir = os.path.join(self.getBuildDir(), "lldb-module-cache")
        self.runCmd(
            'settings set symbols.lldb-index-cache.path "%s"' % (self.cache_dir)
        )
        self.runCmd("settings set symbols.lldb-index-cache.type.symtab true")
        self.build()

        state = self.get_symtab_state_in_new_target()
        self.assertTrue(state & lldb.eSymtabStateParsedFromObjectFile)
        self.assertTrue(state & lldb.eSymtabStateSavedToCache)
        cache_files = self.get_module_cache_files("a.out")
        self.assertEqual(len(cache_files), 1)
        all_plugins_cache_file = cache_files[0]
        state = self.get_symtab_state_in_new_target()
        self.assertTrue(state & lldb.eSymtabStateLoadedFromCache)

        # With a language plugin disabled, the cache file written with all of
        # the plugins enabled isn't used, and a new one is written.
        self.runCmd("plugin disable language.rust")
        self.addTearDownHook(lambda: self.runCmd("plugin enable language.rust"))
        state = self.get_symtab_state_in_new_target()
        self.assertTrue(state & lldb.eSymtabStateParsedFromObjectFile)
        self.assertTrue(state & lldb.eSymtabStateSavedToCache)
        cache_files = self.get_module_cache_files("a.out")
        self.assertEqual(len(cache_files), 2)
        self.assertIn(all_plugins_cache_file, cache_files)
        state = self.get_symtab_state_in_new_target()
        self.assertTrue(state & lldb.eSymtabStateLoadedFromCache)

        # With the plugin enabled again, the original cache file is used.
        self.runCmd("plugin enable language.rust")
        state = self.get_symtab_state_in_new_target()
        self.assertTrue(state & lldb.eSymtabStateLoadedFromCache)
        self.assertEqual(len(self.get_module_cache_files("a.out")), 2)

    def get_symtab_state_in_new_target(self):
        """
        Return the main module's symtab state from a newly created target,
        after releasing the modules of any previous target.
        """
        lldb.SBModule.GarbageCollectAllocatedModules()
        target = self.createTestTarget(load_dependent_modules=False)
        main_module = target.GetModuleAtIndex(0)
        self.assertTrue(main_module.IsValid())
        # GetNumSymbols() doesn't load the symbols when the index cache has a
        # Bloom filter for them, but looking at a symbol does.
        main_module.GetSymbolAtIndex(0)
        state = main_module.GetSymtabState()
        del main_module
        self.dbg.DeleteTarget(target)
        return state
