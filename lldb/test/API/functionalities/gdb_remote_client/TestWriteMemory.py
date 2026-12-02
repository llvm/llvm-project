import lldb
from lldbsuite.support import seven
from lldbsuite.test.lldbtest import *
from lldbsuite.test.decorators import *
from lldbsuite.test.gdbclientutils import *
from lldbsuite.test.lldbgdbclient import GDBRemoteTestBase


class TestWriteMemory(GDBRemoteTestBase):
    def test(self):
        class MyResponder(MockGDBServerResponder):
            def setBreakpoint(self, packet):
                return "OK"

        self.server.responder = MyResponder()
        target = self.dbg.CreateTargetWithFileAndTargetTriple("", "x86_64-pc-linux")
        process = self.connect(target)

        bp = target.BreakpointCreateByAddress(0x1000)
        self.assertTrue(bp.IsValid())
        self.assertEqual(bp.GetNumLocations(), 1)
        bp.SetEnabled(True)
        self.assertTrue(bp.IsEnabled())

        err = lldb.SBError()
        data = str("\x01\x02\x03\x04")
        result = process.WriteMemory(0x1000, data, err)
        self.assertEqual(result, 4)

    def test_error_string(self):
        class MyResponder(MockGDBServerResponder):
            def writeMemory(self, addr, data_hex):
                if addr == 0x1000:
                    return "E01;" + seven.hexlify("region is read-only")
                return "E01"

        self.server.responder = MyResponder()
        target = self.dbg.CreateTargetWithFileAndTargetTriple("", "x86_64-pc-linux")
        process = self.connect(target)

        error = lldb.SBError()
        self.assertEqual(process.WriteMemory(0x1000, "\x01\x02\x03\x04", error), 0)
        self.assertEqual(
            error.GetCString(),
            "memory write failed for 0x1000: region is read-only",
        )

        self.assertEqual(process.WriteMemory(0x2000, "\x01\x02\x03\x04", error), 0)
        self.assertEqual(error.GetCString(), "memory write failed for 0x2000")
