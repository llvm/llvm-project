"""
Test that when a process exits while lldb-server is stopping it, lldb-server
reports the exit, not a stop of a thread that has exited or is exiting.
"""

import os
import signal
import time

import gdbremote_testcase
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil


class TestGdbRemoteExitWhileStopping(gdbremote_testcase.GdbRemoteTestCaseBase):
    def run_until_held(self, run_packets, hold_main=False):
        """Run the inferior until a thread waits in vfork, where SIGSTOP does
        not stop it, and return the process ID and the ID of the thread that
        is not the main thread. By default, that thread is the held one, and
        the main thread has exited. With hold_main, the main thread is held,
        and the other thread can stop."""
        self.build()
        self.set_inferior_startup_launch()
        ready_path = self.getBuildArtifact("ready")
        args = [ready_path] + (["hold-main"] if hold_main else [])
        procs = self.prep_debug_monitor_and_inferior(inferior_args=args)
        self.server_pid = procs["server"].pid
        self.add_process_info_collection_packets()
        self.test_sequence.add_log_lines(run_packets, True)
        context = self.expect_gdbremote_sequence()
        self.reset_test_sequence()
        pid = int(self.parse_process_info_response(context)["pid"], 16)
        lldbutil.wait_for_file_on_target(self, ready_path)

        # /proc lists the main thread until the process exits, as a zombie if
        # the main thread has exited.
        tids = [int(tid) for tid in os.listdir("/proc/{}/task".format(pid))]
        tids.remove(pid)
        self.assertEqual(len(tids), 1)
        self.addTearDownHook(lambda: self.kill_if_left(pid, tids[0]))
        return pid, tids[0]

    def wait_until(self, condition, description):
        """Poll until condition() returns true. The description completes the
        failure message "timed out waiting until"."""
        deadline = time.monotonic() + self.DEFAULT_TIMEOUT
        while not condition():
            if time.monotonic() > deadline:
                self.fail("timed out waiting until " + description)
            time.sleep(0.01)

    def thread_stat(self, pid, tid):
        """Return the fields of the thread's /proc stat file that follow the
        command name, so that field N of proc(5) is at index N - 3."""
        with open("/proc/{}/task/{}/stat".format(pid, tid)) as stat:
            return stat.read().rpartition(")")[2].split()

    def pending_signals(self, pid, tid):
        """Return the mask of the signals pending for the thread itself, not
        for the whole process."""
        with open("/proc/{}/task/{}/status".format(pid, tid)) as status:
            for line in status:
                name, _, value = line.partition(":")
                if name == "SigPnd":
                    return int(value, 16)
        self.fail("thread {} has no SigPnd in its status".format(tid))

    def wait_for_stop_request(self, pid, tid):
        """Wait until lldb-server has asked the thread to stop. The SIGSTOP
        that lldb-server sends stays pending while the thread waits in
        vfork."""
        sigstop = 1 << (int(signal.SIGSTOP) - 1)
        self.wait_until(
            lambda: self.pending_signals(pid, tid) & sigstop,
            "lldb-server asks thread {} to stop".format(tid),
        )

    def wait_for_taken_stop(self, pid, tid):
        """Wait until the thread is in a ptrace stop and lldb-server has taken
        that stop with waitpid, which sets the thread's exit_code, field 52 of
        its stat file, back to 0."""

        def stop_taken():
            fields = self.thread_stat(pid, tid)
            return fields[0] == "t" and fields[49] == "0"

        self.wait_until(stop_taken, "lldb-server takes the stop of thread " + str(tid))

    def kill_held_process(self, pid):
        """Kill the process, whose thread then exits instead of stopping, and
        return the stop reply that reports the exit."""
        os.kill(pid, signal.SIGKILL)
        return "X{:02x}".format(int(signal.SIGKILL))

    def kill_with_server_stopped(self, pid, tids):
        """Kill the process while lldb-server is stopped, and continue
        lldb-server only once each of the threads is in the ptrace stop that
        it makes on its way out, so that lldb-server finds all of them there.
        Return the stop reply that reports the exit."""
        os.kill(self.server_pid, signal.SIGSTOP)
        self.addTearDownHook(self.continue_server)
        self.wait_until(
            lambda: self.thread_stat(self.server_pid, self.server_pid)[0] == "T",
            "lldb-server stops",
        )
        exit_reply = self.kill_held_process(pid)
        # kill() has woken every thread from its ptrace stop, so a thread in a
        # ptrace stop now is in its PTRACE_EVENT_EXIT stop. A kernel that does
        # not make that stop for SIGKILL leaves a zombie instead.
        for tid in tids:
            self.wait_until(
                lambda: self.thread_stat(pid, tid)[0] in ("t", "Z"),
                "thread {} makes its PTRACE_EVENT_EXIT stop".format(tid),
            )
        self.continue_server()
        return exit_reply

    def continue_server(self):
        try:
            os.kill(self.server_pid, signal.SIGCONT)
        except OSError:
            pass  # lldb-server is gone.

    def kill_if_left(self, pid, tid):
        """Kill the process if the test failed before killing it. The held
        thread waits for the vfork child, and the child runs until the process
        is gone, so neither would ever end on its own. /proc lists the thread
        under the PID only while the process lives, so the check cannot match
        another process that has reused the PID."""
        if os.path.exists("/proc/{}/task/{}".format(pid, tid)):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass  # The process is gone.

    @skipUnlessPlatform(["linux"])
    @skipIfRemote  # Reads /proc and signals the inferior.
    @add_test_categories(["llgs"])
    def test_interrupt(self):
        """If the process exits before an interrupt stops it, the reply to the
        interrupt is the exit."""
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
    @skipIfRemote  # Reads /proc and signals the inferior and lldb-server.
    @add_test_categories(["llgs"])
    def test_interrupt_other_thread_stopped(self):
        """If the process exits while an interrupt has stopped one thread but
        not yet the thread that lldb-server picked to report the stop for, the
        reply to the interrupt is the exit."""
        # lldb-server picks the first running thread that it tracks, the held
        # main thread.
        pid, tid = self.run_until_held(["read packet: $vCont;c#a8"], hold_main=True)
        self.test_sequence.add_log_lines(["read packet: {}".format(chr(3))], True)
        self.expect_gdbremote_sequence()
        self.reset_test_sequence()
        self.wait_for_taken_stop(pid, tid)

        exit_reply = self.kill_with_server_stopped(pid, [pid, tid])
        self.test_sequence.add_log_lines(
            ["send packet: ${}#00".format(exit_reply)], True
        )
        self.expect_gdbremote_sequence()

    @skipUnlessPlatform(["linux"])
    @skipIfRemote  # Reads /proc and signals the inferior.
    @add_test_categories(["llgs"])
    def test_vCont_t_nonstop(self):
        """In non-stop mode, if the process exits before a vCont;t stops it,
        the stop notification is the exit."""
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

    @skipUnlessPlatform(["linux"])
    @skipIfRemote  # Reads /proc and signals the inferior and lldb-server.
    @add_test_categories(["llgs"])
    def test_vCont_t_nonstop_other_thread_stopped(self):
        """In non-stop mode, if the process exits while a vCont;t has stopped
        one thread but not yet the thread that lldb-server picked to report the
        stop for, the stop notification is the exit."""
        # lldb-server picks the first running thread that it tracks, the held
        # main thread.
        pid, tid = self.run_until_held(
            [
                "read packet: $QNonStop:1#00",
                "send packet: $OK#00",
                "read packet: $vCont;c#a8",
                "send packet: $OK#00",
            ],
            hold_main=True,
        )
        self.test_sequence.add_log_lines(
            ["read packet: $vCont;t#00", "send packet: $OK#00"], True
        )
        self.expect_gdbremote_sequence()
        self.reset_test_sequence()
        self.wait_for_taken_stop(pid, tid)

        exit_reply = self.kill_with_server_stopped(pid, [pid, tid])
        self.test_sequence.add_log_lines(
            [
                "send packet: %Stop:{}#00".format(exit_reply),
                "read packet: $vStopped#00",
                "send packet: $OK#00",
            ],
            True,
        )
        self.expect_gdbremote_sequence()
