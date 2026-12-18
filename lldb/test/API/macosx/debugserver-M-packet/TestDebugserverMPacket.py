"""
Test that debugserver checks an M packet's length against its data.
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
    def test_length_longer_than_data(self):
        self.build()
        _, process, thread, _ = lldbutil.run_to_source_breakpoint(
            self, "break here", lldb.SBFileSpec("main.c")
        )
        addr = thread.frames[0].FindVariable("memory").GetValueAsAddress()
        # Read with m packets, which bypass lldb's memory cache.
        read_packet = f"m{addr:x},10"
        self.assertEqual(self.send_packet(read_packet), "2d" * 16)

        # 16 bytes declared, 1 byte of data.
        self.assertEqual(self.send_packet(f"M{addr:x},10:41"), "E03")
        self.assertEqual(self.send_packet(read_packet), "2d" * 16)

        # 16 bytes declared, no data.
        self.assertEqual(self.send_packet(f"M{addr:x},10:"), "E03")
        self.assertEqual(self.send_packet(read_packet), "2d" * 16)

        self.assertEqual(self.send_packet(f"M{addr:x},2:4142"), "OK")
        self.assertEqual(self.send_packet(read_packet), "4142" + "2d" * 14)

        # 2 bytes declared, 3 bytes of data.
        self.assertEqual(self.send_packet(f"M{addr:x},2:4142aa"), "E03")
        self.assertEqual(self.send_packet(read_packet), "4142" + "2d" * 14)
