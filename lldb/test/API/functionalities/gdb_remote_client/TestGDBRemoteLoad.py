import lldb
from lldbsuite.test.lldbtest import *
from lldbsuite.test.decorators import *
from lldbsuite.test.gdbclientutils import *
from lldbsuite.test.lldbgdbclient import GDBRemoteTestBase


class TestGDBRemoteLoad(GDBRemoteTestBase):
    class BreakpointResponder(MockGDBServerResponder):
        def setBreakpoint(self, packet):
            return "OK"

        def clearBreakpoint(self, packet):
            return "OK"

    def test_module_load_address(self):
        """Test that setting the load address of a module uses virtual addresses"""
        target = self.createTarget("a.yaml")
        process = self.connect(target)
        module = target.GetModuleAtIndex(0)
        self.assertTrue(module.IsValid())
        self.assertTrue(target.SetModuleLoadAddress(module, 0).Success())
        address = target.ResolveLoadAddress(0x2001)
        self.assertTrue(address.IsValid())
        self.assertEqual(".data", address.GetSection().GetName())

    def test_clear_section_load_address(self):
        """Clearing one section preserves sites in the rest of the module."""
        self.server.responder = self.BreakpointResponder()
        target = self.createTarget("a.yaml")
        self.connect(target)
        module = target.GetModuleAtIndex(0)
        text = module.FindSection(".text")
        data = module.FindSection(".data")
        self.assertSuccess(target.ClearModuleLoadAddress(module))
        self.assertSuccess(target.SetSectionLoadAddress(text, 0x10000))
        self.assertSuccess(target.SetSectionLoadAddress(data, 0x20000))
        bp = target.BreakpointCreateBySBAddress(lldb.SBAddress(text, 0))
        self.assertEqual(bp.GetNumResolvedLocations(), 1)

        listener = lldb.SBListener("unloads")
        mask = lldb.SBTarget.eBroadcastBitModulesUnloaded
        self.assertEqual(target.GetBroadcaster().AddListener(listener, mask), mask)
        event = lldb.SBEvent()

        self.assertSuccess(target.ClearSectionLoadAddress(data))
        self.assertFalse(listener.GetNextEvent(event))
        self.assertEqual(data.GetLoadAddress(target), lldb.LLDB_INVALID_ADDRESS)
        self.assertEqual(text.GetLoadAddress(target), 0x10000)
        self.assertEqual(bp.GetNumResolvedLocations(), 1)

        # Clearing the code section must remove its site even if data remains.
        self.assertSuccess(target.SetSectionLoadAddress(data, 0x20000))
        changes = lldb.SBListener("breakpoint changes")
        changed = lldb.SBTarget.eBroadcastBitBreakpointChanged
        self.assertEqual(target.GetBroadcaster().AddListener(changes, changed), changed)
        loc_id = bp.GetLocationAtIndex(0).GetID()
        self.assertSuccess(target.ClearSectionLoadAddress(text))
        self.assertFalse(listener.GetNextEvent(event))
        self.assertTrue(target.IsLoaded(module))

        # The site is gone, but the location stays for the next load.
        self.assertTrue(changes.GetNextEvent(event))
        self.assertEqual(
            lldb.SBBreakpoint.GetBreakpointEventTypeFromEvent(event),
            lldb.eBreakpointEventTypeLocationsRemoved,
        )
        self.assertEqual(lldb.SBBreakpoint.GetNumBreakpointLocationsFromEvent(event), 1)
        removed = lldb.SBBreakpoint.GetBreakpointLocationAtIndexFromEvent(event, 0)
        self.assertEqual(removed.GetID(), loc_id)
        self.assertEqual(bp.GetNumLocations(), 1)
        self.assertEqual(bp.GetLocationAtIndex(0).GetID(), loc_id)
        self.assertEqual(bp.GetNumResolvedLocations(), 0)
        self.assertFalse(changes.GetNextEvent(event))
        target.GetBroadcaster().RemoveListener(changes, changed)

        self.assertSuccess(target.ClearSectionLoadAddress(data))
        self.assertTrue(listener.GetNextEvent(event))
        self.assertFalse(listener.GetNextEvent(event))
        self.assertFalse(target.IsLoaded(module))

    def test_clear_child_load_address(self):
        """Clearing a child's own mapping leaves its inherited site untouched."""
        self.server.responder = self.BreakpointResponder()
        target = self.createTarget("a.yaml")
        self.connect(target)
        text = target.GetModuleAtIndex(0).FindSection(".text")
        self.assertSuccess(target.SetSectionLoadAddress(text, 0x10000))
        self.assertSuccess(target.SetSectionLoadAddress(text.GetParent(), 0x30000))
        bp = target.BreakpointCreateBySBAddress(lldb.SBAddress(text, 0))
        self.assertPacketLogReceived(["Z0,30000,1"])

        self.assertSuccess(target.ClearSectionLoadAddress(text))
        self.assertEqual(text.GetLoadAddress(target), 0x30000)
        self.assertEqual(bp.GetNumResolvedLocations(), 1)
        self.assertNotIn("z0,30000,1", self.server.responder.packetLog.get_received())

    def test_clear_parent_load_address(self):
        """A breakpoint follows the child's own mapping when its parent unloads."""
        self.server.responder = self.BreakpointResponder()
        target = self.createTarget("a.yaml")
        self.connect(target)
        module = target.GetModuleAtIndex(0)
        text = module.FindSection(".text")
        segment = text.GetParent()
        self.assertSuccess(target.SetSectionLoadAddress(text, 0x10000))
        self.assertSuccess(target.SetSectionLoadAddress(segment, 0x30000))
        bp = target.BreakpointCreateBySBAddress(lldb.SBAddress(text, 0))
        self.assertEqual(text.GetLoadAddress(target), 0x30000)
        self.assertEqual(bp.GetNumResolvedLocations(), 1)

        self.assertSuccess(target.ClearSectionLoadAddress(segment))
        self.assertEqual(text.GetLoadAddress(target), 0x10000)
        self.assertEqual(bp.GetNumResolvedLocations(), 1)
        self.assertPacketLogReceived(["Z0,30000,1", "z0,30000,1", "Z0,10000,1"])

    def test_ram_load(self):
        """Test loading an object file to a target's ram"""
        target = self.createTarget("a.yaml")
        process = self.connect(target)
        self.dbg.HandleCommand("target modules load -l -s0")
        self.assertPacketLogReceived(["M1000,4:c3c3c3c3", "M1004,2:3232"])

    def test_flash_load(self):
        """Test loading an object file to a target's flash memory"""

        class Responder(MockGDBServerResponder):
            def qSupported(self, client_supported):
                return "PacketSize=3fff;QStartNoAckMode+;qXfer:memory-map:read+"

            def qXferRead(self, obj, annex, offset, length):
                if obj == "memory-map":
                    return (
                        self.MEMORY_MAP[offset : offset + length],
                        offset + length < len(self.MEMORY_MAP),
                    )
                return None, False

            def other(self, packet):
                if packet[0:11] == "vFlashErase":
                    return "OK"
                if packet[0:11] == "vFlashWrite":
                    return "OK"
                if packet == "vFlashDone":
                    return "OK"
                return ""

            MEMORY_MAP = """<?xml version="1.0"?>
<memory-map>
  <memory type="ram" start="0x0" length="0x1000"/>
  <memory type="flash" start="0x1000" length="0x1000">
    <property name="blocksize">0x100</property>
  </memory>
  <memory type="ram" start="0x2000" length="0x1D400"/>
</memory-map>
"""

        self.server.responder = Responder()
        target = self.createTarget("a.yaml")
        process = self.connect(target)
        self.dbg.HandleCommand("target modules load -l -s0")
        self.assertPacketLogReceived(
            [
                "vFlashErase:1000,100",
                "vFlashWrite:1000:\xc3\xc3\xc3\xc3",
                "vFlashWrite:1004:\x32\x32",
                "vFlashDone",
            ]
        )
