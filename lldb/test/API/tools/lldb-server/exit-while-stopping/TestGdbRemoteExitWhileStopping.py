"""
Test that lldb-server reports the exit of a process that exits while
lldb-server stops it, rather than a stop of a thread that is gone.
"""

import os
import signal
import time

import gdbremote_testcase
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil


class TestGdbRemoteExitWhileStopping(gdbremote_testcase.GdbRemoteTestCaseBase):
    def run_until_held(self, run_packets):
        """Run the inferior until its only thread waits in vfork, where SIGSTOP
        does not stop it, and return the process and thread IDs."""
        self.build()
        self.set_inferior_startup_launch()
        ready_path = self.getBuildArtifact("ready")
        self.prep_debug_monitor_and_inferior(inferior_args=[ready_path])
        self.add_process_info_collection_packets()
        self.test_sequence.add_log_lines(run_packets, True)
        context = self.expect_gdbremote_sequence()
        self.reset_test_sequence()
        pid = int(self.parse_process_info_response(context)["pid"], 16)
        lldbutil.wait_for_file_on_target(self, ready_path)
        self.addTearDownHook(lambda: self.kill_if_left(pid))

        # The main thread stays as a zombie until the process exits.
        tids = [int(tid) for tid in os.listdir("/proc/{}/task".format(pid))]
        tids.remove(pid)
        self.assertEqual(len(tids), 1)
        return pid, tids[0]

    def pending_signals(self, pid, tid):
        """The mask of the signals pending for the thread alone."""
        with open("/proc/{}/task/{}/status".format(pid, tid)) as status:
            for line in status:
                name, _, value = line.partition(":")
                if name == "SigPnd":
                    return int(value, 16)
        self.fail("thread {} has no SigPnd in its status".format(tid))

    def wait_for_stop_request(self, pid, tid):
        """Wait until lldb-server has asked the thread to stop: the SIGSTOP it
        sends stays pending while the thread waits."""
        sigstop = 1 << (int(signal.SIGSTOP) - 1)
        deadline = time.monotonic() + self.DEFAULT_TIMEOUT
        while not self.pending_signals(pid, tid) & sigstop:
            if time.monotonic() > deadline:
                self.fail("lldb-server did not ask thread {} to stop".format(tid))
            time.sleep(0.01)

    def kill_held_process(self, pid):
        """Kill the process, whose thread then exits instead of stopping, and
        return the exit's stop reply."""
        os.kill(pid, signal.SIGKILL)
        return "X{:02x}".format(int(signal.SIGKILL))

    def kill_if_left(self, pid):
        """Kill the process if a failure ended the test before it did. Its
        thread waits for the vfork child, which runs until the process is
        gone, so neither would end after lldb-server is gone."""
        try:
            # While the process lives, its main thread is a zombie.
            with open("/proc/{}/task/{}/stat".format(pid, pid)) as stat:
                if stat.read().rpartition(")")[2].split()[0] == "Z":
                    os.kill(pid, signal.SIGKILL)
        except OSError:
            pass  # The process is gone.

    @skipUnlessPlatform(["linux"])
    @skipIfRemote  # Reads /proc and signals the inferior.
    @add_test_categories(["llgs"])
    def test_interrupt(self):
        """The reply to an interrupt that the process exits before it stops is
        the exit."""
        pid, tid = self.run_until_held(["read packet: $vCont;c#a8"])
        self.test_sequence.add_log_lines(["read packet: {}".format(chr(3))], True)
        self.expect_gdbremote_sequence()
        self.reset_test_sequence()
        self.wait_for_stop_request(pid, tid)

        exit_reply = self.kill_held_process(pid)
        self.test_sequence.add_log_lines(
            ["send packet: ${}#00".format(exit_reply)], True
        )
        self.expect_gdbremote_sequence()

    @skipUnlessPlatform(["linux"])
    @skipIfRemote  # Reads /proc and signals the inferior.
    @add_test_categories(["llgs"])
    def test_vCont_t_nonstop(self):
        """In non-stop mode, the stop notification for a vCont;t that the
        process exits before it stops is the exit."""
        pid, tid = self.run_until_held(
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
        self.wait_for_stop_request(pid, tid)

        exit_reply = self.kill_held_process(pid)
        self.test_sequence.add_log_lines(
            [
                "send packet: %Stop:{}#00".format(exit_reply),
                "read packet: $vStopped#00",
                "send packet: $OK#00",
            ],
            True,
        )
        self.expect_gdbremote_sequence()
