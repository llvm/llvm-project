import lldb
from lldbsuite.support import seven
from lldbsuite.test.lldbtest import *
from lldbsuite.test.decorators import *
from lldbsuite.test.gdbclientutils import *
from lldbsuite.test.lldbgdbclient import GDBRemoteTestBase


class TestReadMemory(GDBRemoteTestBase):
    def test_x_with_prefix(self):
        class MyResponder(MockGDBServerResponder):
            def qSupported(self, client_features):
                # binary-upload+ indicates we use the gdb style of x packets
                return super().qSupported(client_features) + ";binary-upload+"

            def x(self, addr, length):
                return "bfoobar" if addr == 0x1000 else "E01"

        self.server.responder = MyResponder()
        target = self.dbg.CreateTargetWithFileAndTargetTriple("", "x86_64-pc-linux")
        process = self.connect(target)

        error = lldb.SBError()
        self.assertEqual(b"foobar", process.ReadMemory(0x1000, 10, error))

    def test_x_bare(self):
        class MyResponder(MockGDBServerResponder):
            def x(self, addr, length):
                # The OK response indicates we use the old lldb style.
                if addr == 0 and length == 0:
                    return "OK"
                return "foobar" if addr == 0x1000 else "E01"

        self.server.responder = MyResponder()
        target = self.dbg.CreateTargetWithFileAndTargetTriple("", "x86_64-pc-linux")
        process = self.connect(target)

        error = lldb.SBError()
        self.assertEqual(b"foobar", process.ReadMemory(0x1000, 10, error))

    def test_x_bare_ack_like_payloads(self):
        """Replies whose payload is "+", "-" or "OK" are memory, not acks."""
        memory = {0x1000: "+", 0x2000: "-", 0x3000: "OK"}

        class MyResponder(MockGDBServerResponder):
            def x(self, addr, length):
                if addr == 0 and length == 0:
                    return "OK"
                return memory.get(addr, "E01")

        self.server.responder = MyResponder()
        target = self.dbg.CreateTargetWithFileAndTargetTriple("", "x86_64-pc-linux")
        process = self.connect(target)
        self.runCmd("settings set target.process.disable-memory-cache true")

        for addr, data in memory.items():
            error = lldb.SBError()
            self.assertEqual(
                data.encode(), process.ReadMemory(addr, len(data), error)
            )
            self.assertSuccess(error)

    def test_m_fallback(self):
        class MyResponder(MockGDBServerResponder):
            def x(self, addr, length):
                # If `x` is unsupported, we should fall back to `m`.
                return ""

            def readMemory(self, addr, length):
                return seven.hexlify("foobar") if addr == 0x1000 else "E01"

        self.server.responder = MyResponder()
        target = self.dbg.CreateTargetWithFileAndTargetTriple("", "x86_64-pc-linux")
        process = self.connect(target)

        error = lldb.SBError()
        self.assertEqual(b"foobar", process.ReadMemory(0x1000, 10, error))

    def test_error_string(self):
        class MyResponder(MockGDBServerResponder):
            def readMemory(self, addr, length):
                if addr == 0x1000:
                    return "E01;" + seven.hexlify("no such region")
                return "E01"

        self.server.responder = MyResponder()
        target = self.dbg.CreateTargetWithFileAndTargetTriple("", "x86_64-pc-linux")
        process = self.connect(target)

        error = lldb.SBError()
        process.ReadMemory(0x1000, 10, error)
        self.assertEqual(
            error.GetCString(), "memory read failed for 0x1000: no such region"
        )

        process.ReadMemory(0x2000, 10, error)
        self.assertEqual(error.GetCString(), "memory read failed for 0x2000")
