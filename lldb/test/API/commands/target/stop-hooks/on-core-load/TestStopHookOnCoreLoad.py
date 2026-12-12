"""
Test that stop hooks fire on core load (first stop)
"""

import lldb
import os
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil


class TestStopOnCoreLoad(TestBase):
    NO_DEBUG_INFO_TESTCASE = True

    def test_hook_core_without_stop_reasons(self):
        """This Mach-O core file's threads don't have stop reasons, so no
        thread is more relevant than the others. Make sure the initial-stop
        hooks run once, with an execution context that has the process but no
        thread, and that a hook filtering on a shared library is skipped."""
        core_path = self.getBuildArtifact("test.core")
        self.yaml2obj("test.core.yaml", core_path)

        process = self.load_core_with_context_recorders(core_path)
        self.assertGreater(process.GetNumThreads(), 0)
        self.assertEqual(
            self.hook_contexts(), "Hook unfiltered: process=True thread=False"
        )

    def test_hook_one_thread(self):
        core_path = os.path.join(self.getSourceDir(), "linux-x86_64.core")
        self.do_test(core_path, 3)

    def test_hook_core_without_threads(self):
        """A core file can hold only memory, with no LC_THREAD at all. Make
        sure the initial-stop hooks still run, with an execution context that
        has the process but no thread, and that a hook filtering on a shared
        library, which has no frame to match, is skipped."""
        core_path = self.getBuildArtifact("no-threads.core")
        self.yaml2obj("no-threads.core.yaml", core_path)

        process = self.load_core_with_context_recorders(core_path)
        self.assertEqual(process.GetNumThreads(), 0)
        self.assertEqual(
            self.hook_contexts(), "Hook unfiltered: process=True thread=False"
        )

    def load_core_with_context_recorders(self, core_path):
        """Add two initial-stop hooks that record their execution context, one
        of them filtering on a shared library, then load the core file."""
        self.dbg.SetAsync(False)
        target = self.dbg.CreateTarget("")

        stop_hook_path = os.path.join(self.getSourceDir(), "stop_hook.py")
        self.runCmd(f"command script import {stop_hook_path}")
        self.runCmd(
            "target stop-hook add -I true -P stop_hook.context_recorder "
            "-k name -v unfiltered"
        )
        self.runCmd(
            "target stop-hook add -I true -s libfoo.dylib "
            "-P stop_hook.context_recorder -k name -v filtered"
        )

        process = target.LoadCore(core_path)
        self.assertTrue(process, PROCESS_IS_VALID)
        return process

    def hook_contexts(self):
        result = lldb.SBCommandReturnObject()
        self.dbg.GetCommandInterpreter().HandleCommand("report_hook_contexts", result)
        self.assertTrue(result.Succeeded(), result.GetError())
        return result.GetOutput().strip()

    def do_test(self, core_path, stop_thread):
        # Set debugger into synchronous mode
        self.dbg.SetAsync(False)

        # Create a target by the debugger.
        target = self.dbg.CreateTarget("")

        # load the stop hook module and add the stop hook:
        stop_hook_path = os.path.join(self.getSourceDir(), "stop_hook.py")
        self.runCmd(f"command script import {stop_hook_path}")
        self.runCmd("target stop-hook add -I true -P stop_hook.stop_handler")

        # Load core.
        process = target.LoadCore(core_path)
        self.assertTrue(process, PROCESS_IS_VALID)
        # Now run our report command and make sure we get the right answer.

        result = lldb.SBCommandReturnObject()
        self.dbg.GetCommandInterpreter().HandleCommand("report_command", result)
        print(f"Command Output: '{result.GetOutput}'")

        thread = target.process.GetThreadAtIndex(0)
        # ELF Cores used to report stop reason 0 for all threads, but now that they're
        # filtered we only want to check if the stop_hook was run on threads with
        # stop reasons.
        if thread.is_stopped:
            self.assertIn(
                f"Stop Threads: {stop_thread}", result.GetOutput(), "Ran the stop hook"
            )
