"""
Test number of threads.
"""

import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
import lldbsuite.test.lldbutil as lldbutil


@requireThreadSupport
class NumberOfThreadsTestCase(TestBase):
    NO_DEBUG_INFO_TESTCASE = True

    def setUp(self):
        # Call super's setUp().
        TestBase.setUp(self)
        # Find the line numbers for our break points.
        self.thread3_notify_all_line = line_number(
            "main.cpp", "// Set thread3 break point on notify_all at this line."
        )
        self.thread3_before_lock_line = line_number(
            "main.cpp", "// thread3-before-lock"
        )

    def test_number_of_threads(self):
        """Test number of threads."""
        self.build()
        exe = self.getBuildArtifact("a.out")
        self.runCmd("file " + exe, CURRENT_EXECUTABLE_SET)

        # This should create a breakpoint with 1 location.
        lldbutil.run_break_set_by_file_and_line(
            self, "main.cpp", self.thread3_notify_all_line, num_expected_locations=1
        )

        # The breakpoint list should show 1 location.
        self.expect(
            "breakpoint list -f",
            "Breakpoint location shown correctly",
            substrs=[
                "1: file = 'main.cpp', line = %d, exact_match = 0, locations = 1"
                % self.thread3_notify_all_line
            ],
        )

        # Run the program.
        self.runCmd("run", RUN_SUCCEEDED)

        # Stopped once.
        self.expect(
            "thread list",
            STOPPED_DUE_TO_BREAKPOINT,
            substrs=["stop reason = breakpoint 1."],
        )

        # Get the target process
        target = self.dbg.GetSelectedTarget()
        process = target.GetProcess()

        # Get the number of threads
        num_threads = process.GetNumThreads()

        # Using std::thread may involve extra threads, so we assert that there are
        # at least 4 rather than exactly 4.
        self.assertGreaterEqual(
            num_threads,
            13,
            "Number of expected threads and actual threads do not match.",
        )

    @skipIfDarwin  # rdar://33462362
    def test_unique_stacks(self):
        """Test backtrace unique with multiple threads executing the same stack."""
        self.build()
        exe = self.getBuildArtifact("a.out")
        self.runCmd("file " + exe, CURRENT_EXECUTABLE_SET)

        # Set a break point on the thread3 notify all (should get hit on threads 4-13).
        lldbutil.run_break_set_by_file_and_line(
            self, "main.cpp", self.thread3_before_lock_line, num_expected_locations=1
        )

        # Run the program.
        self.runCmd("run", RUN_SUCCEEDED)

        # Stopped once.
        self.expect(
            "thread list",
            STOPPED_DUE_TO_BREAKPOINT,
            substrs=["stop reason = breakpoint 1."],
        )

        process = self.process()

        # Get the number of threads
        num_threads = process.GetNumThreads()

        # Using std::thread may involve extra threads, so we assert that there are
        # at least 10 thread3's rather than exactly 10.
        self.assertGreaterEqual(
            num_threads,
            10,
            "Number of expected threads and actual threads do not match.",
        )

        # Attempt to walk each of the thread's executing the thread3 function to
        # the same breakpoint.
        def is_thread3(thread):
            for frame in thread:
                if frame.GetFunctionName() is None:
                    continue
                if "thread3" in frame.GetFunctionName():
                    return True
            return False

        expect_threads = []
        for i in range(num_threads):
            thread = process.GetThreadAtIndex(i)
            self.assertTrue(thread.IsValid())
            if not is_thread3(thread):
                continue

            # If we aren't stopped out the thread breakpoint try to resume.
            index_id = thread.GetIndexID()
            if thread.GetStopReason() != lldb.eStopReasonBreakpoint:
                self.runCmd("thread continue %d" % index_id)
            self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonBreakpoint)

            expect_threads.append(index_id)

        # There was a bug where if you used 'thread backtrace unique'
        # we would switch all future backtraces to use the
        # "frame-format-unique" not the "frame-format".  Make
        # sure we don't do that...
        setting_data = self.dbg.GetSetting("frame-format-unique")
        setting_str = setting_data.GetStringValue(1000)
        setting_str = "UNIQUE: " + setting_str
        lldb.SBDebugger.SetInternalVariable(
            "frame-format-unique", setting_str, self.dbg.GetInstanceName()
        )
        # Now that we are stopped, we should have 10 threads waiting in the
        # thread3 function. All of these threads should show as one stack.
        self.expect(
            "thread backtrace unique",
            "Backtrace with unique stack shown correctly",
            substrs=[
                "10 thread(s) #",
                "UNIQUE:",
                "main.cpp:%d" % self.thread3_before_lock_line,
            ],
        )

        # Expand ranges like "#4-#13" to check exactly which threads are listed.
        header = "10 thread(s) "
        lines = self.res.GetOutput().splitlines()
        thread_line = next(line for line in lines if line.startswith(header))
        shown_threads = []
        for item in thread_line[len(header) :].split():
            first, _, last = item.replace("#", "").partition("-")
            shown_threads.extend(range(int(first), int(last or first) + 1))
        self.assertEqual(shown_threads, expect_threads)

        # Make sure setting the unique flag in the command isn't
        # persistent:
        self.expect(
            "thread backtrace",
            "Backtrace unique is not sticky",
            substrs=["UNIQUE:"],
            matching=False,
        )
