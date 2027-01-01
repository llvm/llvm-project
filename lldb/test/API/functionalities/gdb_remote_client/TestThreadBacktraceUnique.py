"""
Test how "thread backtrace unique" lists the threads that share a stack.
"""

import lldb
from lldbsuite.test.lldbtest import *
from lldbsuite.test.decorators import *
from lldbsuite.test.gdbclientutils import *
from lldbsuite.test.lldbgdbclient import GDBRemoteTestBase


class TestThreadBacktraceUnique(GDBRemoteTestBase):
    def test_thread_ranges(self):
        # Threads with the same PC share a stack.
        pcs = [0x2000] + [0x1000] * 8 + [0x2000] * 2 + [0x3000] + [0x2000] * 3

        class MyResponder(MockGDBServerResponder):
            def haltReason(self):
                threads = ",".join("%x" % (i + 1) for i in range(len(pcs)))
                thread_pcs = ",".join("%x" % pc for pc in pcs)
                return "T05thread:1;threads:%s;thread-pcs:%s;" % (threads, thread_pcs)

            def qXferRead(self, obj, annex, offset, length):
                if annex == "target.xml":
                    return (
                        """<?xml version="1.0"?>
                        <target version="1.0">
                          <architecture>i386:x86-64</architecture>
                          <feature name="org.gnu.gdb.i386.core">
                            <reg name="rip" bitsize="64" regnum="0" type="code_ptr" group="general"/>
                          </feature>
                        </target>""",
                        False,
                    )
                return None, False

        self.server.responder = MyResponder()
        target = self.dbg.CreateTarget("")
        process = self.connect(target)
        self.assertEqual(
            [thread.GetIndexID() for thread in process], list(range(1, len(pcs) + 1))
        )

        self.expect(
            "thread backtrace unique",
            substrs=[
                "8 thread(s) #2-#9 \n",
                "6 thread(s) #1 #10 #11 #13-#15 \n",
                "1 thread(s) #12 \n",
            ],
            ordered=False,
        )
