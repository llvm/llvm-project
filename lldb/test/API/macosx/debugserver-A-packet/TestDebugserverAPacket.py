"""
Test that debugserver checks the argument lengths in an A packet.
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
    def test_arglen_past_end(self):
        self.build()
        _, process, _, _ = lldbutil.run_to_source_breakpoint(
            self, "break here", lldb.SBFileSpec("main.c")
        )
        # The A packet only sets the arguments for a launch, so debugserver
        # takes it while it debugs a process. Each argument is
        # "arglen,argnum,hex-encoded arg", with arglen in decimal counting
        # the hex characters.
        self.assertEqual(self.send_packet("A4,0,6162"), "OK")
        self.assertEqual(self.send_packet("A4,0,6162,0,1,"), "OK")
        self.assertEqual(self.send_packet("A6,0,6162"), "E03")
        self.assertEqual(self.send_packet("A4,0,6162,100,1,6364"), "E03")

        process.Continue()
        self.assertState(process.GetState(), lldb.eStateExited)
