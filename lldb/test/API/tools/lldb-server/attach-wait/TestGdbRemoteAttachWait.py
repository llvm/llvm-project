import os
import time

import gdbremote_testcase
import lldbgdbserverutils
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbtest_config
from lldbsuite.test import lldbutil


# On Windows, lldb-server can attach to the target while the shim's
# CreateProcess is still creating it. CreateProcess then fails with
# ERROR_ACCESS_DENIED and the target never runs. rdar://193975513
@skipIfWindows
@skipIfMTE  # MTE security transition shims restrict socket operations.
class TestGdbRemoteAttachWait(gdbremote_testcase.GdbRemoteTestCaseBase):
    SHARED_BUILD_TESTCASE = False

    def setUp(self):
        super().setUp()
        self._stub_log = lldbutil.append_to_process_working_directory(self, "stub.log")
        if self.getDebugServer() == "debugserver":
            log_flags = 0x2 | (0x800000 if lldbtest_config.channels else 0)
            log_args = ["--log-flags=%#x" % log_flags]
        else:
            channels = lldbtest_config.channels + ["lldb process"]
            log_args = ["--log-channels=" + ":".join(channels)]
        self.debug_monitor_extra_args += ["--log-file=" + self._stub_log] + log_args

    def _wait_for_stub_to_wait(self):
        message = "waiting for '%s' to appear" % self._exe_to_attach
        deadline = time.monotonic() + self.DEFAULT_TIMEOUT
        while True:
            log = lldbutil.read_file_on_target(self, self._stub_log)
            if message.lower() in log.lower():
                return
            if time.monotonic() > deadline:
                self.fail("The stub did not log %r." % message)
            time.sleep(0.1)

    def _set_up_inferior(self):
        exe_to_attach = "%s_%d" % (self.testMethodName, os.getpid())
        self.build(dictionary={"EXE": exe_to_attach, "CXX_SOURCES": "main.cpp"})
        self._exe_to_attach = lldbutil.install_to_target(
            self, self.getBuildArtifact(exe_to_attach)
        )
        self.build(dictionary={"EXE": "shim", "CXX_SOURCES": "shim.cpp"})

    def _launch_inferior(self, pid_file_name):
        pid_file = lldbutil.append_to_process_working_directory(self, pid_file_name)
        shim = self.spawnSubprocess(
            self.getBuildArtifact("shim"), [self._exe_to_attach, pid_file]
        )
        self.assertIsNotNone(shim)
        self.assertGreater(shim.pid, 0)
        self.assertTrue(lldbgdbserverutils.process_is_running(shim.pid, True))
        return pid_file

    def _wait_for_pid(self, pid_file):
        return int(lldbutil.wait_for_file_on_target(self, pid_file))

    def _launch_and_wait_for_init(self):
        return self._wait_for_pid(self._launch_inferior("launched_before_attach"))

    def _resume_inferior(self):
        self.reset_test_sequence()
        self.test_sequence.add_log_lines(["read packet: $c#63"], True)
        self.expect_gdbremote_sequence()

    def _attach_packet(self, packet_type):
        return "read packet: ${};{}#00".format(
            packet_type,
            lldbgdbserverutils.gdbremote_hex_encode_string(self._exe_to_attach),
        )

    def test_attach_with_vAttachWait(self):
        self._set_up_inferior()

        self.set_inferior_startup_attach_manually()
        server = self.connect_to_debug_monitor()
        self.do_handshake()

        # Launch the first inferior (we shouldn't attach to this one).
        self._launch_and_wait_for_init()

        self.test_sequence.add_log_lines([self._attach_packet("vAttachWait")], True)
        # Run the stream until attachWait.
        context = self.expect_gdbremote_sequence()
        self.assertIsNotNone(context)

        self._wait_for_stub_to_wait()

        # Launch the second inferior (we SHOULD attach to this one).
        pid_file = self._launch_inferior("launched_after_attach")

        # Make sure the attach succeeded.
        self.test_sequence.add_log_lines(
            [
                {
                    "direction": "send",
                    "regex": r"^\$T([0-9a-fA-F]{2})[^#]*#[0-9a-fA-F]{2}$",
                    "capture": {1: "stop_signal_hex"},
                },
            ],
            True,
        )
        self.add_process_info_collection_packets()

        # Run the stream sending the response..
        context = self.expect_gdbremote_sequence()
        self.assertIsNotNone(context)

        # Gather process info response.
        process_info = self.parse_process_info_response(context)
        self.assertIsNotNone(process_info)

        # Ensure the process id matches what we expected.
        pid_text = process_info.get("pid", None)
        self.assertIsNotNone(pid_text)
        reported_pid = int(pid_text, base=16)
        self._resume_inferior()
        self.assertEqual(reported_pid, self._wait_for_pid(pid_file))

    def test_launch_before_attach_with_vAttachOrWait(self):
        self._set_up_inferior()

        self.set_inferior_startup_attach_manually()
        server = self.connect_to_debug_monitor()
        self.do_handshake()

        pid = self._launch_and_wait_for_init()

        # Add attach packets.
        self.test_sequence.add_log_lines(
            [
                # Do the attach.
                self._attach_packet("vAttachOrWait"),
                # Expect a stop notification from the attach.
                {
                    "direction": "send",
                    "regex": r"^\$T([0-9a-fA-F]{2})[^#]*#[0-9a-fA-F]{2}$",
                    "capture": {1: "stop_signal_hex"},
                },
            ],
            True,
        )
        self.add_process_info_collection_packets()

        # Run the stream
        context = self.expect_gdbremote_sequence()
        self.assertIsNotNone(context)

        # Gather process info response
        process_info = self.parse_process_info_response(context)
        self.assertIsNotNone(process_info)

        # Ensure the process id matches what we expected.
        pid_text = process_info.get("pid", None)
        self.assertIsNotNone(pid_text)
        reported_pid = int(pid_text, base=16)
        self.assertEqual(reported_pid, pid)

    def test_launch_after_attach_with_vAttachOrWait(self):
        self._set_up_inferior()

        self.set_inferior_startup_attach_manually()
        server = self.connect_to_debug_monitor()
        self.do_handshake()

        self.test_sequence.add_log_lines([self._attach_packet("vAttachOrWait")], True)
        # Run the stream until attachWait.
        context = self.expect_gdbremote_sequence()
        self.assertIsNotNone(context)

        self._wait_for_stub_to_wait()

        # Launch the inferior.
        pid_file = self._launch_inferior("launched_after_attach")

        # Make sure the attach succeeded.
        self.test_sequence.add_log_lines(
            [
                {
                    "direction": "send",
                    "regex": r"^\$T([0-9a-fA-F]{2})[^#]*#[0-9a-fA-F]{2}$",
                    "capture": {1: "stop_signal_hex"},
                },
            ],
            True,
        )
        self.add_process_info_collection_packets()

        # Run the stream sending the response..
        context = self.expect_gdbremote_sequence()
        self.assertIsNotNone(context)

        # Gather process info response.
        process_info = self.parse_process_info_response(context)
        self.assertIsNotNone(process_info)

        # Ensure the process id matches what we expected.
        pid_text = process_info.get("pid", None)
        self.assertIsNotNone(pid_text)
        reported_pid = int(pid_text, base=16)
        self._resume_inferior()
        self.assertEqual(reported_pid, self._wait_for_pid(pid_file))
