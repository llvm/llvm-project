import lldb
from lldbsuite.test.lldbtest import *
from lldbsuite.test.decorators import *
from lldbsuite.test.gdbclientutils import *
from lldbsuite.test.lldbgdbclient import GDBRemoteTestBase


class TestThreadNameEscaping(GDBRemoteTestBase):
    def test(self):
        """Thread and queue names are escaped for display. The SB API returns
        them unchanged."""
        name = "\x1b[31mnäme\x1b[0m"
        queue = "\x1b]0;queue\x07"

        class MyResponder(MockGDBServerResponder):
            def haltReason(self):
                return "T02thread:1;hexname:%s;qname:%s;qkind:serial;qserialnum:1;" % (
                    name.encode().hex(),
                    queue.encode().hex(),
                )

        self.server.responder = MyResponder()
        target = self.dbg.CreateTarget("")
        process = self.connect(target)

        thread = process.GetThreadAtIndex(0)
        self.assertEqual(thread.GetName(), name)
        self.assertEqual(thread.GetQueueName(), queue)

        self.expect(
            "thread list",
            substrs=[
                "name = '\\U0000001b[31mnäme\\U0000001b[0m'",
                "queue = '\\U0000001b]0;queue\\a'",
            ],
        )
        self.assertNotIn("\x1b", self.res.GetOutput())
