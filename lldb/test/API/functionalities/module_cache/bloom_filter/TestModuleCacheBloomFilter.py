"""Test that a module's cached Bloom filters defer loading its symbol table."""

import gc
import glob
import json
import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil
import os
import re
import shutil
import struct
import time


@requireNotWasm("modules carry no build ID to cache on")
class ModuleCacheBloomFilterTestcase(TestBase):
    # Each test gets a build directory, and so an index cache, of its own: the
    # tests count cache files, and some change the built files.
    SHARED_BUILD_TESTCASE = False

    def setUp(self):
        TestBase.setUp(self)
        self.cache_dir = os.path.join(self.getBuildDir(), "lldb-module-cache")
        self.runCmd(
            'settings set symbols.lldb-index-cache.path "%s"' % (self.cache_dir)
        )
        # Bloom filters are on by default, the symbol table cache isn't.
        self.runCmd("settings set symbols.lldb-index-cache.type.symtab true")
        self.build()

    def get_cache_files(self, kind):
        return glob.glob(os.path.join(self.cache_dir, "llvmcache-*a.out*-%s-*" % kind))

    def get_stats(self):
        return_obj = lldb.SBCommandReturnObject()
        self.ci.HandleCommand("statistics dump", return_obj, False)
        return json.loads(return_obj.GetOutput())

    def create_module(self):
        target = self.createTestTarget(load_dependent_modules=False)
        module = target.GetModuleAtIndex(0)
        self.assertTrue(module.IsValid())
        return module

    def delete_target(self):
        # Nothing may keep the module alive, or the next target would reuse it.
        self.dbg.DeleteTarget(self.dbg.GetTargetAtIndex(0))
        gc.collect()
        lldb.SBDebugger.MemoryPressureDetected()
        self.assertEqual(lldb.SBModule.GetNumberAllocatedModules(), 0)

    @no_debug_info_test
    @skipIfWindows
    def test(self):
        """Test that a.out's symbols stay deferred until a lookup needs them."""
        # The first session saves the symbol table and its Bloom filter.
        module = self.create_module()
        num_symbols = module.GetNumSymbols()
        self.assertGreater(num_symbols, 0)
        self.assertEqual(len(self.get_cache_files("symtab")), 1)
        self.assertEqual(len(self.get_cache_files("bloomfilter")), 1)
        self.assertEqual(self.get_stats()["totalSymbolTablesSavedToCache"], 1)

        module = None
        self.delete_target()
        module = self.create_module()

        # The number of symbols is in the Bloom filter's cache file, so asking
        # for it doesn't load the symbol table.
        self.assertEqual(module.GetNumSymbols(), num_symbols)
        stats = self.get_stats()
        self.assertEqual(stats["totalSymbolTablesLoaded"], 0)
        self.assertEqual(
            self.get_a_out_stats(stats)["symbolTableSymbolCount"], num_symbols
        )
        self.assertFalse(self.is_a_out_symtab_loaded())

        # The Bloom filter rules out names that aren't in the symbol table.
        for name in ["no_such_symbol", "no_such_symbol_2", "_no_such_symbol"]:
            self.assertEqual(module.FindSymbols(name).GetSize(), 0, name)
        self.assertEqual(self.get_stats()["totalSymbolTablesLoaded"], 0)

        # a.out only calls printf, so printf isn't in its Bloom filter.  On ELF
        # it's an undefined symbol, and the filter has only the weak ones (see
        # test_weak_undefined_symbol_in_filter).  On Mach-O it's a trampoline
        # symbol, and the name indexes have none of those.
        self.assertEqual(module.FindSymbols("printf").GetSize(), 0)
        self.assertEqual(self.get_stats()["totalSymbolTablesLoaded"], 0)

        symbols = module.FindSymbols("bloom_filter_test_function")
        self.assertEqual(symbols.GetSize(), 1)
        stats = self.get_stats()
        self.assertEqual(stats["totalSymbolTablesLoaded"], 1)
        self.assertEqual(stats["totalSymbolTablesLoadedFromCache"], 1)

        self.assertEqual(module.FindSymbols("no_such_symbol").GetSize(), 0)
        self.assertEqual(module.FindSymbols("main").GetSize(), 1)

        # Lookups other than by name, like regex lookups, load the symbol table.
        module = symbols = None
        self.delete_target()
        module = self.create_module()
        self.assertEqual(self.get_stats()["totalSymbolTablesLoaded"], 0)
        self.expect(
            "image lookup -r -s bloom_filter_test_func",
            substrs=["bloom_filter_test_function"],
        )
        self.assertEqual(self.get_stats()["totalSymbolTablesLoaded"], 1)

        # Without its Bloom filter, a.out's symbol table loads from the cache,
        # and the filter is saved again.
        module = symbols = None
        self.delete_target()
        for path in self.get_cache_files("bloomfilter"):
            os.remove(path)
        module = self.create_module()
        self.assertEqual(module.FindSymbols("no_such_symbol").GetSize(), 0)
        self.assertEqual(self.get_stats()["totalSymbolTablesLoaded"], 1)
        self.assertEqual(len(self.get_cache_files("bloomfilter")), 1)

    def get_a_out_stats(self, stats=None):
        for module in (stats or self.get_stats())["modules"]:
            if module["path"].endswith("a.out"):
                return module
        self.fail("a.out is not in the statistics")

    def is_a_out_symtab_loaded(self):
        module = self.get_a_out_stats()
        return (
            module["symbolTableLoadedFromCache"]
            or module["symbolTableParsedFromObjectFile"]
        )

    def get_symbols(self, module):
        symbols = []
        for i in range(module.GetNumSymbols()):
            symbol = module.GetSymbolAtIndex(i)
            symbols.append(
                (
                    symbol.GetName(),
                    symbol.GetType(),
                    hex(symbol.GetStartAddress().GetFileAddress()),
                    symbol.IsExternal(),
                    symbol.IsSynthetic(),
                )
            )
        return symbols

    def slide_text_segment(self, path, slide):
        """Add slide to the file addresses of the __TEXT segment and its
        sections in the thin 64-bit little-endian Mach-O file at path, in
        place. Returns the segment's original file address."""
        LC_SEGMENT_64 = 0x19
        with open(path, "r+b") as f:
            data = bytearray(f.read())
            # mach_header_64: magic, then ncmds at offset 16, 32 bytes in all.
            magic, ncmds = struct.unpack_from("<I12xI", data, 0)
            self.assertEqual(magic, 0xFEEDFACF, path)
            offset = 32
            for _ in range(ncmds):
                cmd, cmdsize = struct.unpack_from("<II", data, offset)
                segname = data[offset + 8 : offset + 24].rstrip(b"\0")
                if cmd == LC_SEGMENT_64 and segname == b"__TEXT":
                    # segment_command_64: vmaddr at offset 24, nsects at 64,
                    # then the section_64s, 80 bytes each, with addr at 32.
                    (vmaddr,) = struct.unpack_from("<Q", data, offset + 24)
                    struct.pack_into("<Q", data, offset + 24, vmaddr + slide)
                    (nsects,) = struct.unpack_from("<I", data, offset + 64)
                    for i in range(nsects):
                        addr_offset = offset + 72 + i * 80 + 32
                        (addr,) = struct.unpack_from("<Q", data, addr_offset)
                        struct.pack_into("<Q", data, addr_offset, addr + slide)
                    f.seek(0)
                    f.write(data)
                    return vmaddr
                offset += cmdsize
        self.fail("no __TEXT segment in " + path)

    @no_debug_info_test
    @skipIfWindows
    def test_deferred_load_statistics(self):
        """Test that `statistics dump` reports a deferred load and its cause."""
        # First session:  nothing is deferred, so there is nothing to report.
        module = self.create_module()
        self.assertGreater(module.GetNumSymbols(), 0)
        stats = self.get_stats()
        self.assertNotIn("symbolTableDeferredLoad", self.get_a_out_stats(stats))
        self.assertEqual(stats["totalSymbolTablesDeferred"], 0)
        self.assertEqual(stats["totalDeferredSymbolTableLoads"], 0)

        # Second session:  the symbols are deferred until a name lookup.
        module = None
        self.delete_target()
        module = self.create_module()
        stats = self.get_stats()
        self.assertEqual(
            self.get_a_out_stats(stats)["symbolTableDeferredLoad"]["loaded"], False
        )
        self.assertEqual(stats["totalSymbolTablesDeferred"], 1)
        self.assertEqual(stats["totalDeferredSymbolTableLoads"], 0)
        self.assertNotIn("slowestDeferredSymbolTableLoad", stats)

        self.assertEqual(module.FindSymbols("bloom_filter_test_function").GetSize(), 1)
        stats = self.get_stats()
        deferred_load = self.get_a_out_stats(stats)["symbolTableDeferredLoad"]
        self.assertEqual(deferred_load["loaded"], True)
        self.assertEqual(deferred_load["reason"], "PrepareForNameLookup")
        self.assertEqual(deferred_load["matchedName"], "bloom_filter_test_function")
        self.assertGreaterEqual(deferred_load["time"], deferred_load["lockWaitTime"])
        self.assertGreaterEqual(deferred_load["lockWaitTime"], 0)
        # The symbol table cache has the name indexes too, so none were built.
        self.assertEqual(deferred_load["indexTime"], 0)
        self.assertNotEqual(deferred_load["thread"], "")
        self.assertEqual(stats["totalSymbolTablesDeferred"], 0)
        self.assertEqual(stats["totalDeferredSymbolTableLoads"], 1)
        self.assertEqual(
            stats["totalDeferredSymbolTableLoadTime"], deferred_load["time"]
        )
        self.assertEqual(
            stats["totalDeferredSymbolTableIndexTime"], deferred_load["indexTime"]
        )
        slowest = stats["slowestDeferredSymbolTableLoad"]
        self.assertTrue(slowest["path"].endswith("a.out"), slowest["path"])
        self.assertEqual(slowest["reason"], "PrepareForNameLookup")
        self.assertEqual(slowest["time"], deferred_load["time"])
        self.assertEqual(slowest["indexTime"], deferred_load["indexTime"])

        # Third session:  for other loads, the reason is the function that
        # needed the symbols, and there is no matched name.
        module = None
        self.delete_target()
        module = self.create_module()
        self.expect(
            "image lookup -r -s bloom_filter_test_func",
            substrs=["bloom_filter_test_function"],
        )
        deferred_load = self.get_a_out_stats()["symbolTableDeferredLoad"]
        self.assertEqual(deferred_load["loaded"], True)
        self.assertEqual(
            deferred_load["reason"], "AppendSymbolIndexesMatchingRegExAndType"
        )
        self.assertNotIn("matchedName", deferred_load)

    @no_debug_info_test
    @skipIfWindows
    def test_deferred_load_statistics_totals(self):
        """Test that `statistics dump` adds up the deferred loads of several
        modules and names the slowest one."""
        # Without the symbol table cache, the lookup after each deferred load
        # builds the name indexes, so every indexTime is nonzero.
        self.runCmd("settings set symbols.lldb-index-cache.type.symtab false")
        exes = ["a.out", "b.out", "c.out"]
        for exe in exes[1:]:
            self.build(dictionary={"EXE": exe})

        def create_modules():
            target = self.createTestTarget(load_dependent_modules=False)
            modules = [target.GetModuleAtIndex(0)]
            for exe in exes[1:]:
                module = target.AddModule(self.getBuildArtifact(exe), None, None)
                self.assertTrue(module.IsValid(), exe)
                modules.append(module)
            return modules

        def lookup(modules):
            for module in modules:
                self.assertEqual(
                    module.FindSymbols("bloom_filter_test_function").GetSize(), 1
                )

        # First session:  building the name indexes saves the Bloom filters.
        modules = create_modules()
        lookup(modules)
        self.assertEqual(
            len(glob.glob(os.path.join(self.cache_dir, "llvmcache-*bloomfilter*"))),
            len(exes),
        )

        # Second session:  each module's lookup loads its deferred symbols.
        modules = None
        self.delete_target()
        modules = create_modules()
        self.assertEqual(self.get_stats()["totalSymbolTablesDeferred"], len(exes))
        lookup(modules)
        stats = self.get_stats()
        loads = []
        for exe in exes:
            for module in stats["modules"]:
                if module["path"].endswith(exe):
                    loads.append((module["path"], module["symbolTableDeferredLoad"]))
        self.assertEqual(len(loads), len(exes))
        for _, load in loads:
            self.assertEqual(load["loaded"], True)
            self.assertGreater(load["time"], 0)
            self.assertGreater(load["indexTime"], 0)
        self.assertEqual(stats["totalDeferredSymbolTableLoads"], len(exes))
        self.assertAlmostEqual(
            stats["totalDeferredSymbolTableLoadTime"],
            sum(load["time"] for _, load in loads),
            places=9,
        )
        self.assertAlmostEqual(
            stats["totalDeferredSymbolTableIndexTime"],
            sum(load["indexTime"] for _, load in loads),
            places=9,
        )
        # The slowest load is the one that kept a thread waiting the longest,
        # counting the name indexing that a name lookup does next.
        path, slowest = max(loads, key=lambda p: p[1]["time"] + p[1]["indexTime"])
        reported = stats["slowestDeferredSymbolTableLoad"]
        self.assertEqual(reported["path"], path)
        self.assertEqual(reported["time"], slowest["time"])
        self.assertEqual(reported["indexTime"], slowest["indexTime"])

    @no_debug_info_test
    @skipIfWindows
    def test_regex_searches_load_deferred_symbols_first(self):
        """Test that a regex breakpoint and a function name completion load the
        deferred symbols of every module before they search, which the Bloom
        filters can't answer."""
        exes = ["a.out", "b.out", "c.out"]
        for exe in exes[1:]:
            self.build(dictionary={"EXE": exe})

        def create_modules():
            target = self.createTestTarget(load_dependent_modules=False)
            modules = [target.GetModuleAtIndex(0)]
            for exe in exes[1:]:
                module = target.AddModule(self.getBuildArtifact(exe), None, None)
                self.assertTrue(module.IsValid(), exe)
                modules.append(module)
            return target, modules

        def deferred_loads():
            loads = {}
            for module in self.get_stats()["modules"]:
                for exe in exes:
                    if module["path"].endswith(exe):
                        loads[exe] = module["symbolTableDeferredLoad"]
            self.assertEqual(len(loads), len(exes))
            return loads

        def lookup(modules):
            for module in modules:
                self.assertEqual(
                    module.FindSymbols("bloom_filter_test_function").GetSize(), 1
                )

        # First session:  building the name indexes saves the Bloom filters.
        target, modules = create_modules()
        lookup(modules)

        # Second session:  a regex breakpoint loads every module's symbols,
        # then searches them.
        target = modules = None
        self.delete_target()
        target, modules = create_modules()
        self.assertEqual(self.get_stats()["totalSymbolTablesDeferred"], len(exes))
        bkpt = target.BreakpointCreateByRegex("^bloom_filter_test_func")
        self.assertEqual(bkpt.GetNumLocations(), len(exes))
        for exe, load in deferred_loads().items():
            self.assertTrue(load["loaded"], exe)
            self.assertEqual(load["reason"], "ResolveBreakpoint", exe)

        # Third session:  so does completing a function name, which matches
        # the prefix by regular expression.
        target = modules = bkpt = None
        self.delete_target()
        target, modules = create_modules()
        self.assertEqual(self.get_stats()["totalSymbolTablesDeferred"], len(exes))
        self.complete_from_to(
            "breakpoint set --name bloom_filter_test_f",
            "breakpoint set --name bloom_filter_test_function",
        )
        for exe, load in deferred_loads().items():
            self.assertTrue(load["loaded"], exe)
            self.assertEqual(load["reason"], "DoCompletion", exe)

    @no_debug_info_test
    @skipIfWindows
    @skipIfRemote
    def test_undefined_symbol_not_in_filter(self):
        """Test that a.out's Bloom filter rules out printf, which it calls."""
        module = self.create_module()
        self.assertGreater(module.GetNumSymbols(), 0)
        self.assertEqual(len(self.get_cache_files("bloomfilter")), 1)

        module = None
        self.delete_target()
        module = self.create_module()
        self.assertEqual(module.FindSymbols("printf").GetSize(), 0)
        self.assertFalse(self.is_a_out_symtab_loaded())

        # An expression that calls printf doesn't match it in a.out's filter
        # either.
        # Break on exit, not main, whose name is in a.out's Bloom filter: that
        # breakpoint would load a.out's symbols.
        log_path = self.getBuildArtifact("symtab.log")
        self.runCmd("breakpoint set -n exit")
        self.runCmd("run")
        self.expect("process status", substrs=["stopped", "stop reason = breakpoint"])
        self.assertFalse(self.is_a_out_symtab_loaded())
        self.runCmd("log enable -v -f %s lldb symbol" % log_path)
        self.expect('expression -- (int)printf("\\n")', substrs=["(int) $0 = 1"])
        self.runCmd("log disable lldb symbol")
        with open(log_path) as f:
            text = f.read()
        # Check the log, not whether the symbols are loaded: the expression can
        # load them for other reasons, like finding the address class of the
        # entry point it returns to.
        self.assertNotRegex(text, r'positive match for "printf" in [^\n]*a\.out')

        self.assertEqual(module.FindSymbols("main").GetSize(), 1)
        self.assertTrue(self.is_a_out_symtab_loaded())

    @no_debug_info_test
    @skipUnlessDarwin
    def test_debug_map_while_deferred(self):
        """Test that a deferred a.out finds its debug info by its debug map."""
        # Without a dSYM, a.out's debug info is in the .o files that its debug
        # map (N_OSO symbols) names. While a.out's symbols are deferred, the
        # Bloom filter's cache file answers HasDebugMap(), and a wrong answer
        # would cost a.out its debug info.
        shutil.rmtree(self.getBuildArtifact("a.out.dSYM"), ignore_errors=True)
        line = line_number("main.c", "return i * 3;")
        module = self.create_module()
        self.assertEqual(module.FindSymbols("main").GetSize(), 1)
        self.assertEqual(len(self.get_cache_files("bloomfilter")), 1)

        module = None
        self.delete_target()
        log_path = self.getBuildArtifact("debug-map.log")
        self.runCmd('log enable -v -f "%s" lldb symbol' % log_path)
        module = self.create_module()
        target = self.dbg.GetSelectedTarget()
        breakpoint = target.BreakpointCreateByLocation("main.c", line)
        self.runCmd("log disable lldb symbol")
        with open(log_path) as f:
            text = f.read()
        self.assertRegex(
            text, r"loaded the Bloom filter for [^\n]*a\.out[^\n]*has_debugmap=true"
        )
        # The line table comes from main.o, through the debug map.
        self.assertEqual(breakpoint.GetNumLocations(), 1)

    @no_debug_info_test
    @skipIfWindows
    def test_weak_undefined_symbol_in_filter(self):
        """Test that lookups find a weak undefined symbol while deferred."""
        # bloom_filter_undefined_symbol is a weak undefined symbol in a.out. An
        # expression that uses it gets a null address only if a lookup finds
        # it, so unlike other undefined symbols, its name is in the Bloom filter
        # and lookups find it while a.out's symbols are deferred.
        module = self.create_module()
        symbols = module.FindSymbols("bloom_filter_undefined_symbol")
        self.assertEqual(symbols.GetSize(), 1)
        self.assertEqual(
            symbols.GetContextAtIndex(0).GetSymbol().GetType(),
            lldb.eSymbolTypeUndefined,
        )

        module = symbols = None
        self.delete_target()
        module = self.create_module()
        self.assertFalse(self.is_a_out_symtab_loaded())
        symbols = module.FindSymbols("bloom_filter_undefined_symbol")
        self.assertEqual(symbols.GetSize(), 1)
        self.assertEqual(
            symbols.GetContextAtIndex(0).GetSymbol().GetType(),
            lldb.eSymbolTypeUndefined,
        )
        self.assertTrue(self.is_a_out_symtab_loaded())

    @no_debug_info_test
    @skipIfWindows
    def test_without_index_cache(self):
        """Test that Bloom filters work without the symbol table cache."""
        self.runCmd("settings set symbols.lldb-index-cache.type.symtab false")
        module = self.create_module()
        num_symbols = module.GetNumSymbols()
        self.assertGreater(num_symbols, 0)
        self.assertEqual(len(self.get_cache_files("symtab")), 0)
        self.assertEqual(len(self.get_cache_files("bloomfilter")), 1)

        module = None
        self.delete_target()
        module = self.create_module()
        self.assertEqual(module.GetNumSymbols(), num_symbols)
        self.assertEqual(module.FindSymbols("no_such_symbol").GetSize(), 0)
        self.assertEqual(self.get_stats()["totalSymbolTablesLoaded"], 0)
        self.assertEqual(module.FindSymbols("main").GetSize(), 1)
        self.assertEqual(self.get_stats()["totalSymbolTablesLoaded"], 1)
        self.assertEqual(len(self.get_cache_files("symtab")), 0)

        # With bloom-filter false, no filter is saved.
        module = None
        self.delete_target()
        for path in self.get_cache_files("bloomfilter"):
            os.remove(path)
        self.runCmd("settings set symbols.lldb-index-cache.type.bloom-filter false")
        module = self.create_module()
        self.assertGreater(module.GetNumSymbols(), 0)
        self.assertEqual(len(self.get_cache_files("bloomfilter")), 0)

    @no_debug_info_test
    @skipIfWindows
    def test_force_disable(self):
        """Test that the force-disable setting saves no Bloom filter."""
        self.runCmd("settings set symbols.lldb-index-cache.force-disable true")
        module = self.create_module()
        self.assertGreater(module.GetNumSymbols(), 0)
        self.assertEqual(len(self.get_cache_files("bloomfilter")), 0)
        self.assertEqual(len(self.get_cache_files("symtab")), 0)

    @no_debug_info_test
    @skipIfWindows
    def test_language_plugins_select_the_filter_file(self):
        """Test that each set of language plugins has its own filter file."""
        # The language plugins decide which names are indexed, and so are in
        # the Bloom filter, so an LLDB with different plugins uses its own
        # filter file. Turn off the symbol table cache so that the filter is
        # built from what this LLDB indexes, not from a cached symbol table.
        self.runCmd("settings set symbols.lldb-index-cache.type.symtab false")
        module = self.create_module()
        self.assertGreater(module.GetNumSymbols(), 0)
        filter_files = self.get_cache_files("bloomfilter")
        self.assertEqual(len(filter_files), 1)
        all_plugins_filter_file = filter_files[0]

        # With a plugin disabled, the original filter isn't used: the symbols
        # are loaded straight away and a new filter is written for next time.
        module = None
        self.delete_target()
        self.runCmd("plugin disable language.rust")
        self.addTearDownHook(lambda: self.runCmd("plugin enable language.rust"))
        module = self.create_module()
        module.GetNumSymbols()
        self.assertTrue(self.is_a_out_symtab_loaded())
        filter_files = self.get_cache_files("bloomfilter")
        self.assertEqual(len(filter_files), 2)
        self.assertIn(all_plugins_filter_file, filter_files)
        # The next session with the plugin disabled uses the new filter.
        module = None
        self.delete_target()
        module = self.create_module()
        module.GetNumSymbols()
        self.assertFalse(self.is_a_out_symtab_loaded())

        # With the plugin enabled again, the original filter is used.
        module = None
        self.delete_target()
        self.runCmd("plugin enable language.rust")
        module = self.create_module()
        module.GetNumSymbols()
        self.assertFalse(self.is_a_out_symtab_loaded())
        self.assertEqual(len(self.get_cache_files("bloomfilter")), 2)

    @no_debug_info_test
    @skipIfWindows
    def test_signature_mismatch(self):
        """Test that cache files with the wrong signature are replaced."""
        log_path = self.getBuildArtifact("symtab.log")
        module = self.create_module()
        self.assertGreater(module.GetNumSymbols(), 0)

        # Flip a byte of the UUID in each cache file's signature, which starts
        # with a byte for the kind of entry and one for the UUID's size.  The
        # signature is at offset 12 in the Bloom filter file, after a 4 byte
        # version, symbol count and flags, and at offset 0 in the symbol table
        # file.
        for kind, offset in [("bloomfilter", 12), ("symtab", 0)]:
            paths = self.get_cache_files(kind)
            self.assertEqual(len(paths), 1)
            with open(paths[0], "r+b") as f:
                f.seek(offset + 2)
                byte = f.read(1)
                f.seek(offset + 2)
                f.write(bytes([byte[0] ^ 0xFF]))

        module = None
        self.delete_target()
        self.runCmd("log enable -f %s lldb symbol" % log_path)
        module = self.create_module()
        # Both cache files are rejected, so the symbol table is parsed.
        self.assertEqual(module.FindSymbols("no_such_symbol").GetSize(), 0)
        self.runCmd("log disable lldb symbol")
        with open(log_path) as f:
            text = f.read()
        self.assertIn("Bloom filter cache file for", text)
        self.assertIn("symbol table cache file for", text)
        self.assertIn("doesn't match the object file", text)
        self.assertIn("parsing the full symbol table", text)
        # New files replaced the rejected ones.
        self.assertEqual(len(self.get_cache_files("bloomfilter")), 1)
        self.assertEqual(len(self.get_cache_files("symtab")), 1)

        # The next session uses the new files.
        module = None
        self.delete_target()
        module = self.create_module()
        self.assertEqual(module.FindSymbols("no_such_symbol").GetSize(), 0)
        self.assertEqual(self.get_stats()["totalSymbolTablesLoaded"], 0)

    @no_debug_info_test
    @skipIfWindows
    def test_symbol_count_mismatch_is_logged(self):
        """Test that a wrong recorded symbol count is logged when loading."""
        log_path = self.getBuildArtifact("symtab.log")
        module = self.create_module()
        num_symbols = module.GetNumSymbols()
        self.assertGreater(num_symbols, 0)

        # Change the symbol count in the Bloom filter file, which follows its 4
        # byte version, in the host's byte order. Nothing else checks it, so
        # the filter is still used.
        wrong_num_symbols = num_symbols + 5
        paths = self.get_cache_files("bloomfilter")
        self.assertEqual(len(paths), 1)
        with open(paths[0], "r+b") as f:
            f.seek(4)
            f.write(struct.pack("=I", wrong_num_symbols))

        # Until the symbols are loaded, the count comes from the file.
        module = None
        self.delete_target()
        module = self.create_module()
        self.assertEqual(module.GetNumSymbols(), wrong_num_symbols)
        self.assertFalse(self.is_a_out_symtab_loaded())

        self.runCmd("log enable -f %s lldb symbol" % log_path)
        self.assertEqual(module.FindSymbols("main").GetSize(), 1)
        self.runCmd("log disable lldb symbol")
        self.assertTrue(self.is_a_out_symtab_loaded())
        self.assertEqual(module.GetNumSymbols(), num_symbols)
        with open(log_path) as f:
            text = f.read()
        self.assertRegex(
            text,
            r"the symbols loaded for [^\n]*a\.out from the index cache don't "
            r"match what its Bloom filter's cache file recorded, [^\n]*"
            r"num_symbols=%d \(recorded %d\)" % (num_symbols, wrong_num_symbols),
        )

        # A count that matches isn't logged.
        module = None
        self.delete_target()
        for path in self.get_cache_files("bloomfilter"):
            os.remove(path)
        module = self.create_module()
        self.assertGreater(module.GetNumSymbols(), 0)
        module = None
        self.delete_target()
        module = self.create_module()
        self.runCmd("log enable -f %s lldb symbol" % log_path)
        self.assertEqual(module.FindSymbols("main").GetSize(), 1)
        self.runCmd("log disable lldb symbol")
        with open(log_path) as f:
            text = f.read()
        self.assertIn("loaded the symbol table", text)
        self.assertNotIn("Bloom filter's cache file recorded", text)

    @no_debug_info_test
    @skipIfWindows
    def test_empty_file_is_replaced(self):
        """Test that an empty Bloom filter file is replaced."""
        module = self.create_module()
        self.assertGreater(module.GetNumSymbols(), 0)
        paths = self.get_cache_files("bloomfilter")
        self.assertEqual(len(paths), 1)

        # An empty Bloom filter file can't be used, and the cache never replaces
        # a file, so MapOrReadCachedData() removes it.  The session loads the
        # symbols from the symbol table cache, with their name indexes, and
        # saves a new filter.
        open(paths[0], "w").close()
        module = None
        self.delete_target()
        module = self.create_module()
        self.assertEqual(self.get_stats()["totalSymbolTablesLoaded"], 1)
        paths = self.get_cache_files("bloomfilter")
        self.assertEqual(len(paths), 1)
        self.assertGreater(os.path.getsize(paths[0]), 0)

        # The next session defers the symbols with the new filter.
        module = None
        self.delete_target()
        module = self.create_module()
        self.assertEqual(module.FindSymbols("no_such_symbol").GetSize(), 0)
        self.assertEqual(self.get_stats()["totalSymbolTablesLoaded"], 0)

    @no_debug_info_test
    @skipIfWindows
    def test_cache_files_are_marked_used(self):
        """Test that a deferred session marks only the filter's file used."""
        module = self.create_module()
        self.assertGreater(module.GetNumSymbols(), 0)
        [symtab_path] = self.get_cache_files("symtab")
        [bloom_filter_path] = self.get_cache_files("bloomfilter")

        # Make both look unused for 30 days, which pruning would remove.
        old_atime = time.time() - 30 * 24 * 60 * 60
        for path in [symtab_path, bloom_filter_path]:
            os.utime(path, (old_atime, os.stat(path).st_mtime))

        # A module that only uses the Bloom filter marks just the filter's file
        # used.  Pruning can then remove the symbol table's file, as a.out's
        # symbols can always be parsed again.  (Memory modules differ, see
        # MemoryModuleSymtabCacheTest.)
        module = None
        self.delete_target()
        module = self.create_module()
        self.assertEqual(module.FindSymbols("no_such_symbol").GetSize(), 0)
        self.assertEqual(self.get_stats()["totalSymbolTablesLoaded"], 0)
        self.assertGreater(
            os.stat(bloom_filter_path).st_atime, old_atime + 24 * 60 * 60
        )
        self.assertLess(os.stat(symtab_path).st_atime, old_atime + 60 * 60)

    def get_a_out_symtab_flags(self):
        """Return a.out's flags in `image list --symtab-state-flags`."""
        result = lldb.SBCommandReturnObject()
        self.ci.HandleCommand("image list --symtab-state-flags --fullpath", result)
        self.assertTrue(result.Succeeded(), result.GetError())
        for line in result.GetOutput().splitlines():
            if "a.out" in line:
                return re.match(r"\[\s*\d+\]\s+(\S+)", line).group(1)
        self.fail("a.out isn't in the image list")

    @no_debug_info_test
    @skipIfWindows
    def test_symtab_state_has_cached_bloom_filter(self):
        """Test that the symbol table's state, and the flags that `image list`
        shows, say when a Bloom filter is in the index cache."""
        flag = lldb.eSymtabStateHasCachedBloomFilter
        module = self.create_module()
        # First session:  the symbols are parsed and the name indexes are built,
        # which saves the filter.
        self.assertGreater(module.GetNumSymbols(), 0)
        self.assertEqual(len(self.get_cache_files("bloomfilter")), 1)
        self.assertNotEqual(module.GetSymtabState() & flag, 0)
        self.assertTrue(set("FWB") <= set(self.get_a_out_symtab_flags()))

        # Second session:  the filter is loaded, and loading the symbols is
        # deferred.
        module = None
        self.delete_target()
        module = self.create_module()
        self.assertGreater(module.GetNumSymbols(), 0)
        self.assertFalse(self.is_a_out_symtab_loaded())
        self.assertNotEqual(module.GetSymtabState() & flag, 0)
        self.assertEqual(self.get_a_out_symtab_flags(), "B")
        # Loading the symbols doesn't take the filter out of the cache.
        self.assertGreater(module.FindSymbols("main").GetSize(), 0)
        self.assertTrue(self.is_a_out_symtab_loaded())
        self.assertEqual(len(self.get_cache_files("bloomfilter")), 1)
        self.assertNotEqual(module.GetSymtabState() & flag, 0)
        self.assertTrue(set("CB") <= set(self.get_a_out_symtab_flags()))

        # Third session:  with Bloom filters off, there is none to report,
        # though the first session's filter file is still in the cache.
        module = None
        self.delete_target()
        self.runCmd("settings set symbols.lldb-index-cache.type.bloom-filter false")
        module = self.create_module()
        self.assertGreater(module.FindSymbols("main").GetSize(), 0)
        self.assertEqual(module.GetSymtabState() & flag, 0)
        self.assertNotIn("B", self.get_a_out_symtab_flags())

    @no_debug_info_test
    @skipIfWindows
    def test_setting_and_logging(self):
        """Test the bloom-filter setting and the Bloom filter log messages."""
        log_path = self.getBuildArtifact("symtab.log")

        def enable_log(category="symbol", verbose=False):
            self.runCmd(
                "log enable %s-f %s lldb %s"
                % ("-v " if verbose else "", log_path, category)
            )

        def read_log(category="symbol"):
            self.runCmd("log disable lldb %s" % category)
            with open(log_path) as f:
                return f.read()

        # The first session parses the symbols and saves a Bloom filter.
        enable_log(verbose=True)
        module = self.create_module()
        self.assertGreater(module.GetNumSymbols(), 0)
        text = read_log()
        self.assertIn("parsing the full symbol table", text)
        self.assertNotIn("from the index cache", text)
        self.assertNotIn("loaded the Bloom filter", text)

        # The next session defers them until a lookup of main.
        module = None
        self.delete_target()
        enable_log(verbose=True)
        module = self.create_module()
        self.assertEqual(module.FindSymbols("no_such_symbol").GetSize(), 0)
        text = read_log()
        self.assertIn("loaded the Bloom filter", text)
        # These are what HasDebugMap() and HasSourceFiles() answer while the
        # symbols are deferred. On Darwin a.out has a debug map, and N_SO
        # entries for its source files; elsewhere it has STT_FILE symbols.
        self.assertRegex(
            text,
            r"(?m)\d+ symbols, has_debugmap=%s, has_source_files=true$"
            % ("true" if self.platformIsDarwin() else "false"),
        )
        self.assertNotIn("loaded the symbol table", text)
        enable_log(verbose=True)
        self.assertEqual(module.FindSymbols("main").GetSize(), 1)
        text = read_log()
        self.assertIn("loaded the symbol table", text)
        self.assertNotIn("parsing the full symbol table", text)

        # Verbose logging says why the symbol table was loaded.
        module = None
        self.delete_target()
        self.runCmd("log enable -v -f %s lldb symbol" % log_path)
        module = self.create_module()
        self.assertEqual(module.FindSymbols("no_such_symbol").GetSize(), 0)
        self.assertEqual(module.FindSymbols("main").GetSize(), 1)
        self.runCmd("log disable lldb symbol")
        with open(log_path) as f:
            text = f.read()
        self.assertNotIn('positive match for "no_such_symbol"', text)
        self.assertIn('positive match for "main"', text)

        module = None
        self.delete_target()
        self.runCmd("log enable -v -f %s lldb symbol" % log_path)
        module = self.create_module()
        self.expect(
            "image lookup -r -s bloom_filter_test_func",
            substrs=["bloom_filter_test_function"],
        )
        self.runCmd("log disable lldb symbol")
        with open(log_path) as f:
            text = f.read()
        self.assertNotIn("positive match", text)
        self.assertIn("which the Bloom filter can't answer", text)

        # Without verbose logging none of those messages is logged.
        module = None
        self.delete_target()
        enable_log()
        module = self.create_module()
        self.assertEqual(module.FindSymbols("main").GetSize(), 1)
        text = read_log()
        self.assertIn("loaded the symbol table", text)
        self.assertNotIn("loaded the Bloom filter", text)
        self.assertNotIn("positive match", text)

        # With bloom-filter false, the cached filter isn't loaded.
        module = None
        self.delete_target()
        self.runCmd("settings set symbols.lldb-index-cache.type.bloom-filter false")
        enable_log(verbose=True)
        module = self.create_module()
        self.assertEqual(module.FindSymbols("no_such_symbol").GetSize(), 0)
        self.assertEqual(self.get_stats()["totalSymbolTablesLoaded"], 1)
        self.assertNotIn("loaded the Bloom filter", read_log())

        # Nor is a new filter saved.
        module = None
        self.delete_target()
        for path in self.get_cache_files("bloomfilter"):
            os.remove(path)
        module = self.create_module()
        self.assertGreater(module.GetNumSymbols(), 0)
        self.assertEqual(len(self.get_cache_files("bloomfilter")), 0)

        # The messages are in the "lldb module" log channel too.
        module = None
        self.delete_target()
        self.runCmd("settings set symbols.lldb-index-cache.type.bloom-filter true")
        enable_log("module")
        module = self.create_module()
        self.assertEqual(module.FindSymbols("main").GetSize(), 1)
        self.assertIn("loaded the symbol table", read_log("module"))

    @no_debug_info_test
    @skipUnlessDarwin
    def test_dsym_with_different_segment_addresses(self):
        """Test that deferred and parsed symbols match with a slid dSYM."""
        # When a dSYM's segment addresses differ from its binary's, as for a
        # binary in the shared cache, LLDB installs the dSYM's addresses over
        # the binary's sections. Parsing the binary's symbol table needs the
        # binary's addresses, so it must happen first, even if a Bloom filter
        # deferred loading the symbols. Only parsing depends on this (the
        # symbol table cache stores section offsets), so turn the cache off.
        self.runCmd("settings set symbols.lldb-index-cache.type.symtab false")
        dsym = self.getBuildArtifact("a.out.dSYM/Contents/Resources/DWARF/a.out")
        slide = 0x1000000
        text_addr = self.slide_text_segment(dsym, slide)

        # The first run parses the symbol table before it installs the dSYM's
        # addresses, so each symbol moves with its section.
        module = self.create_module()
        expected = self.get_symbols(module)
        self.assertEqual(
            module.FindSection("__TEXT").GetFileAddress(), text_addr + slide
        )
        main = module.FindSymbol("main")
        self.assertTrue(main.IsValid())
        self.assertGreaterEqual(
            main.GetStartAddress().GetFileAddress(), text_addr + slide
        )
        self.assertEqual(len(self.get_cache_files("bloomfilter")), 1)

        # The next run defers loading the symbols, and has to load them before
        # it installs the dSYM's addresses, to get the same symbols.
        module = None
        self.delete_target()
        log_path = self.getBuildArtifact("symtab.log")
        self.runCmd("log enable -v -f %s lldb symbol" % log_path)
        module = self.create_module()
        symbols = self.get_symbols(module)
        self.runCmd("log disable lldb symbol")
        with open(log_path) as f:
            self.assertRegex(
                f.read(),
                r"loaded the Bloom filter for [^\n]*a\.out \(",
            )
        self.assertEqual(symbols, expected)
        self.assertEqual(module.GetNumSymbols(), len(expected))
