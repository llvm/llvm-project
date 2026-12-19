"""
Test saving a minidump where multiple threads' stacks share a memory region.
"""

import os
import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil


@requireThreadSupport
class ProcessSaveCoreMinidumpSharedStackRegionsTestCase(TestBase):
    @requireMinidumpSave
    @skipUnlessArch("x86_64")
    @skipUnlessPlatform(["linux"])
    def test_save_minidump_threads_share_stack_region(self):
        self.build()
        core_path = self.getBuildArtifact("core.dmp")
        target = None
        core_target = None
        try:
            target, process, _, _ = lldbutil.run_to_source_breakpoint(
                self, "// break before join", lldb.SBFileSpec("main.cpp")
            )

            expected_sps = {
                thread.GetThreadID(): thread.GetFrameAtIndex(0).GetSP()
                for thread in process
            }
            region_ends = []
            for sp in expected_sps.values():
                region = lldb.SBMemoryRegionInfo()
                self.assertSuccess(process.GetMemoryRegionInfo(sp, region))
                region_ends.append(region.GetRegionEnd())
            self.assertLess(
                len(set(region_ends)),
                len(region_ends),
                "expected multiple threads' stacks in one memory region",
            )

            options = lldb.SBSaveCoreOptions()
            options.SetOutputFile(lldb.SBFileSpec(core_path))
            options.SetPluginName("minidump")
            options.SetStyle(lldb.eSaveCoreStackOnly)
            self.assertSuccess(process.SaveCore(options))

            core_target = self.dbg.CreateTarget(None)
            core_process = core_target.LoadCore(core_path)
            self.assertTrue(core_process, PROCESS_IS_VALID)

            core_sps = {
                thread.GetThreadID(): thread.GetFrameAtIndex(0).GetSP()
                for thread in core_process
            }
            self.assertEqual(core_sps, expected_sps)

            for thread in core_process:
                error = lldb.SBError()
                core_process.ReadMemory(thread.GetFrameAtIndex(0).GetSP(), 1, error)
                self.assertSuccess(error)
        finally:
            if target:
                self.assertTrue(self.dbg.DeleteTarget(target))
            if core_target:
                self.assertTrue(self.dbg.DeleteTarget(core_target))
            if os.path.isfile(core_path):
                os.unlink(core_path)
