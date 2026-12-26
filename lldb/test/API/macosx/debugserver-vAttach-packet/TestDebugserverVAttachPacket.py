"""
Test that debugserver rejects a vAttachName packet with an odd number of hex
characters in the process name.
"""

import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil


@requireDarwin
class TestCase(TestBase):
    NO_DEBUG_INFO_TESTCASE = True

    def send_packet(self, packet):
        return lldbutil.send_packet_get_reply(self, packet)

    @skipIfOutOfTreeDebugserver
    def test_odd_length_name(self):
        self.build()
        _, process, _, _ = lldbutil.run_to_source_breakpoint(
            self, "break here", lldb.SBFileSpec("main.c")
        )
        # debugserver rejects a malformed name before it tries to attach, so
        # this doesn't disturb the process being debugged.
        self.assertEqual(self.send_packet("vAttachName;616"), "E03")
        self.assertEqual(self.send_packet("vAttachName;6"), "E03")

        process.Continue()
        self.assertState(process.GetState(), lldb.eStateExited)
