import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil


@requireWindows
@skipIfWindowsAndNoLLDBServer
class TestSuspendedThread(TestBase):
    SHARED_BUILD_TESTCASE = False
    NO_DEBUG_INFO_TESTCASE = True

    def test_continue_from_breakpoint(self):
        self.build()
        _, process, _, _ = lldbutil.run_to_source_breakpoint(
            self, "// break here", lldb.SBFileSpec("main.c")
        )
        process.Continue()
        self.assertState(process.GetState(), lldb.eStateExited)
        self.assertEqual(process.GetExitStatus(), 1)

    def test_continue_after_attach(self):
        self.build()
        exe = self.getBuildArtifact("a.out")
        ready = lldbutil.append_to_process_working_directory(self, "ready")
        go = lldbutil.append_to_process_working_directory(self, "go")
        popen = self.spawnSubprocess(exe, [ready, go])
        lldbutil.wait_for_file_on_target(self, ready)

        target = self.dbg.CreateTarget(exe)
        error = lldb.SBError()
        process = target.AttachToProcessWithID(self.dbg.GetListener(), popen.pid, error)
        self.assertSuccess(error)

        open(go, "w").close()
        process.Continue()
        self.assertState(process.GetState(), lldb.eStateExited)
        self.assertEqual(process.GetExitStatus(), 1)
