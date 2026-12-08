"""
Test that lldb-server answers an interrupt of a process that has no thread
left to stop, because the process is exiting, with the process's exit.
"""

import os
import signal
import time

import gdbremote_testcase
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestGdbRemoteInterruptExitingProcess(gdbremote_testcase.GdbRemoteTestCaseBase):
    def run_until_main_thread_exits(self, run_packets):
        """Run the inferior until its main thread, the only thread that
        lldb-server traces, has exited, and return the process ID. A thread
        that lldb-server does not trace keeps the process from exiting, which
        leaves lldb-server as an exiting process does while its main thread
        finishes its exit: with no thread to stop and no exit to report."""
        self.build()
        self.set_inferior_startup_launch()
        self.prep_debug_monitor_and_inferior()
        self.add_process_info_collection_packets()
        self.test_sequence.add_log_lines(run_packets, True)
        context = self.expect_gdbremote_sequence()
        self.reset_test_sequence()
        pid = int(self.parse_process_info_response(context)["pid"], 16)

        # The main thread stays a zombie until the process exits.
        deadline = time.monotonic() + self.DEFAULT_TIMEOUT
        while self.thread_state(pid, pid) != "Z":
            if time.monotonic() > deadline:
                self.fail("the main thread of process {} did not exit".format(pid))
            time.sleep(0.01)
        self.addTearDownHook(lambda: self.kill_if_left(pid))
        return pid

    def thread_state(self, pid, tid):
        """The state letter of the thread, as ps shows it."""
        with open("/proc/{}/task/{}/stat".format(pid, tid)) as stat:
            # The state follows the thread's name, which is in parentheses.
            return stat.read().rpartition(")")[2].split()[0]

    def kill_process(self, pid):
        """Kill the process and return the stop reply for its exit."""
        os.kill(pid, signal.SIGKILL)
        return "X{:02x}".format(int(signal.SIGKILL))

    def kill_if_left(self, pid):
        """Kill the process if a failure ended the test before it did. The
        thread that lldb-server does not trace would keep it alive after
        lldb-server is gone."""
        try:
            # While the process lives, its main thread is a zombie.
            if self.thread_state(pid, pid) == "Z":
                os.kill(pid, signal.SIGKILL)
        except OSError:
            pass  # The process is gone.

    @skipUnlessPlatform(["linux"])
    @skipIfRemote  # Reads /proc and signals the inferior.
    @add_test_categories(["llgs"])
    def test_interrupt(self):
        """The reply to an interrupt of a process with no thread left to stop
        is its exit."""
        pid = self.run_until_main_thread_exits(["read packet: $vCont;c#a8"])
        # The interrupt has no reply of its own, so follow it with a qEcho.
        # lldb-server handles packets in order, so once the echo arrives, it
        # has handled the interrupt, and the process can be killed.
        self.test_sequence.add_log_lines(
            [
                "read packet: {}".format(chr(3)),
                "read packet: $qEcho:1#00",
                "send packet: $qEcho:1#00",
            ],
            True,
        )
        self.expect_gdbremote_sequence()
        self.reset_test_sequence()

        exit_reply = self.kill_process(pid)
        self.test_sequence.add_log_lines(
            ["send packet: ${}#00".format(exit_reply)], True
        )
        self.expect_gdbremote_sequence()

    @skipUnlessPlatform(["linux"])
    @skipIfRemote  # Reads /proc and signals the inferior.
    @add_test_categories(["llgs"])
    def test_vCont_t_nonstop(self):
        """In non-stop mode, a vCont;t of a process with no thread left to
        stop succeeds, and the stop notification for it is the exit."""
        pid = self.run_until_main_thread_exits(
            [
                "read packet: $QNonStop:1#00",
                "send packet: $OK#00",
                "read packet: $vCont;c#a8",
                "send packet: $OK#00",
            ]
        )
        self.test_sequence.add_log_lines(
            ["read packet: $vCont;t#00", "send packet: $OK#00"], True
        )
        self.expect_gdbremote_sequence()
        self.reset_test_sequence()

        exit_reply = self.kill_process(pid)
        self.test_sequence.add_log_lines(
            [
                "send packet: %Stop:{}#00".format(exit_reply),
                "read packet: $vStopped#00",
                "send packet: $OK#00",
            ],
            True,
        )
        self.expect_gdbremote_sequence()
