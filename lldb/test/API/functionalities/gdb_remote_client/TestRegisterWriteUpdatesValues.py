"""
Test that an SBValue of a register that is kept across a write to the
register reads the value written.
"""

from lldbsuite.test.decorators import skipIfXmlSupportMissing
from lldbsuite.test.gdbclientutils import MockGDBServerResponder
from lldbsuite.test.lldbgdbclient import GDBRemoteTestBase

TARGET_XML = """<?xml version="1.0"?>
<target version="1.0">
  <architecture>i386:x86-64</architecture>
  <feature name="org.gnu.gdb.i386.core">
    <reg name="rip" bitsize="64" regnum="0" generic="pc"/>
    <reg name="rax" bitsize="64" regnum="1"/>
  </feature>
</target>"""


class RegisterResponder(MockGDBServerResponder):
    """Keeps the registers that lldb writes."""

    def __init__(self):
        super().__init__()
        self.registers = {0: "00" * 8, 1: "11" + "00" * 7}

    def qXferRead(self, obj, annex, offset, length):
        if obj == "features" and annex == "target.xml":
            return TARGET_XML, False
        return None, False

    def haltReason(self):
        return "T05thread:1;"

    def readRegister(self, register):
        return self.registers[register]

    def writeRegister(self, register, value_hex):
        self.registers[register] = value_hex
        return "OK"


class TestRegisterWriteUpdatesValues(GDBRemoteTestBase):
    @skipIfXmlSupportMissing
    def test(self):
        self.server.responder = RegisterResponder()
        target = self.createTarget("a.yaml")
        process = self.connect(target)
        frame = process.GetThreadAtIndex(0).GetFrameAtIndex(0)

        kept = frame.FindRegister("rax")
        self.assertEqual(kept.GetValueAsUnsigned(), 0x11)
        # Write the register through another SBValue.
        self.assertTrue(frame.FindRegister("rax").SetValueFromCString("0x22"))
        self.assertEqual(kept.GetValueAsUnsigned(), 0x22)
        # "register write" gives the thread a new register context each time.
        self.runCmd("register write rax 0x33")
        self.assertEqual(kept.GetValueAsUnsigned(), 0x33)
        self.runCmd("register write rax 0x44")
        self.assertEqual(kept.GetValueAsUnsigned(), 0x44)
        # Moving a module also gives the thread a new register context, and
        # the kept value is not updated before the write that follows.
        self.assertSuccess(target.SetModuleLoadAddress(target.modules[0], 0x10000))
        self.assertEqual(frame.FindRegister("rax").GetValueAsUnsigned(), 0x44)
        self.assertTrue(kept.SetValueFromCString("0x55"))
        self.assertEqual(frame.FindRegister("rax").GetValueAsUnsigned(), 0x55)
