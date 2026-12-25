"""
Test how lldb builds its thread list from the thread IDs that stop replies list.
"""

import lldb
from lldbsuite.test.lldbtest import *
from lldbsuite.test.decorators import *
from lldbsuite.test.gdbclientutils import *
from lldbsuite.test.lldbgdbclient import GDBRemoteTestBase


def stop_reply(stopped_tid, all_tids):
    """Return a stop reply that reports thread stopped_tid as stopped and lists
    all_tids as every thread of the process."""
    return "T05thread:%x;threads:%s;reason:exception;description:%s;" % (
        stopped_tid,
        ",".join("%x" % tid for tid in all_tids),
        "stopped".encode().hex(),
    )


class TestThreadListUpdate(GDBRemoteTestBase):
    def test_threads_across_stops(self):
        """The first stop reply lists threads 1, 2 and 3, and the second lists
        threads 4, 3 and 1. lldb should keep threads 1 and 3 with their index
        IDs, drop thread 2, add thread 4 with a new index ID, and list the
        threads in index ID order."""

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
        # The stub reported the threads as 4, 3 and 1, but the thread list is in
        # index ID order.
        self.assertEqual([thread.GetThreadID() for thread in process], [1, 3, 4])

    def test_thread_listed_twice(self):
        """A stop reply that lists thread 1 twice should give lldb one thread
        with ID 1."""

        class MyResponder(MockGDBServerResponder):
            def haltReason(self):
                return stop_reply(1, [1, 2, 1])

        self.server.responder = MyResponder()
        target = self.dbg.CreateTargetWithFileAndTargetTriple("", "x86_64-pc-linux")
        process = self.connect(target)
        self.assertEqual([thread.GetThreadID() for thread in process], [1, 2])
