"""
Test that the memory a stop reply expedites is in the memory cache before the
OS plug-in updates the thread list.
"""

import lldb
from lldbsuite.test.lldbtest import *
from lldbsuite.test.decorators import *
from lldbsuite.test.gdbclientutils import *
from lldbsuite.test.lldbgdbclient import GDBRemoteTestBase


class TestStopReplyMemoryForOSPlugin(GDBRemoteTestBase):
    def test(self):
        class MyResponder(MockGDBServerResponder):
            def cont(self):
                return "T01reason:signal;memory:0x8000=0102030405060708;"

        self.server.responder = MyResponder()
        target = self.createTarget("a.yaml")
        process = self.connect(target)
        python_os_plugin_path = os.path.join(
            self.getSourceDir(), "operating_system_reads_memory.py"
        )
        self.runCmd(
            "settings set target.process.python-os-plugin-path '{}'".format(
                python_os_plugin_path
            )
        )
        self.assertEqual(process.GetNumThreads(), 1)

        # The first stop reply expedites no memory, so the plug-in reads it
        # from the stub.
        self.assertTrue(
            self.reads_of_expedited_address(), "the plug-in did not read 0x8000"
        )

        num_packets = len(self.server.responder.packetLog.get_received())
        process.Continue()
        self.assertEqual(process.GetNumThreads(), 1)
        self.assertEqual(
            self.reads_of_expedited_address(num_packets),
            [],
            "the plug-in read 0x8000 from the stub although the stop reply "
            "expedites it",
        )

    def reads_of_expedited_address(self, start=0):
        """The received memory-read packets that cover 0x8000."""
        received = self.server.responder.packetLog.get_received()[start:]
        return [
            packet
            for packet in received
            if any(
                addr <= 0x8000 < addr + size
                for addr, size in parse_memory_read_ranges(packet)
            )
        ]
