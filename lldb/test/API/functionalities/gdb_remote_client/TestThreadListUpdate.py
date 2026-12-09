"""
Test that across stops, lldb keeps the thread, and so the index ID, of each
thread ID that the stop replies still list, creates a thread for a new ID, and
drops the thread of an ID that the next stop reply does not list.
"""

import lldb
from lldbsuite.test.lldbtest import *
from lldbsuite.test.decorators import *
from lldbsuite.test.gdbclientutils import *
from lldbsuite.test.lldbgdbclient import GDBRemoteTestBase


def stop_reply(tid, threads):
    """A stop reply for thread tid that lists the thread IDs in threads."""
    return "T05thread:%x;threads:%s;reason:exception;description:%s;" % (
        tid,
        ",".join("%x" % thread for thread in threads),
        "stopped".encode().hex(),
    )


class TestThreadListUpdate(GDBRemoteTestBase):
    def test_threads_across_stops(self):
        class MyResponder(MockGDBServerResponder):
            def haltReason(self):
                return stop_reply(1, [1, 2, 3])

            def cont(self):
                # Thread 2 is gone, thread 4 is new, and the list has another
                # order.
                return stop_reply(3, [4, 3, 1])

        self.server.responder = MyResponder()
        target = self.dbg.CreateTargetWithFileAndTargetTriple("", "x86_64-pc-linux")
        process = self.connect(target)
        before = {thread.GetThreadID(): thread.GetIndexID() for thread in process}
        self.assertEqual(sorted(before), [1, 2, 3])

        self.assertSuccess(process.Continue())
        after = {thread.GetThreadID(): thread.GetIndexID() for thread in process}
        self.assertEqual(sorted(after), [1, 3, 4])
        self.assertEqual(after[1], before[1])
        self.assertEqual(after[3], before[3])
        self.assertGreater(after[4], max(before.values()))
        self.assertFalse(process.GetThreadByID(2).IsValid())
