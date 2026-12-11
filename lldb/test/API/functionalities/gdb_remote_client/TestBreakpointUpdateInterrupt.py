import json
import threading

import lldb
from lldbsuite.test import lldbutil
from lldbsuite.test.gdbclientutils import *
from lldbsuite.test.lldbgdbclient import GDBRemoteTestBase


class TestBreakpointUpdateInterrupt(GDBRemoteTestBase):
    class Responder(MockGDBServerResponder):
        def __init__(self, multi_breakpoint):
            super().__init__()
            self.multi_breakpoint = multi_breakpoint
            self.resumes = threading.Semaphore(0)
            self.packets = []

        def qSupported(self, client_supported):
            features = super().qSupported(client_supported)
            if self.multi_breakpoint:
                features += ";jMultiBreakpoint+"
            return features

        def qfThreadInfo(self):
            return "m1"

        def qC(self):
            return "QC1"

        def haltReason(self):
            return "T05thread:1;"

        def cont(self):
            self.packets.append("continue")
            self.resumes.release()
            return self.RESPONSE_NONE

        def interrupt(self):
            self.packets.append("interrupt")
            return "T02thread:1;"

        def setBreakpoint(self, packet):
            self.packets.append(packet)
            return "OK"

        def clearBreakpoint(self, packet):
            self.packets.append(packet)
            return "OK"

        def other(self, packet):
            prefix = "jMultiBreakpoint:"
            if not packet.startswith(prefix):
                return super().other(packet)
            payload = unescape_binary(packet[len(prefix) :])
            requests = json.loads(payload)["breakpoint_requests"]
            self.packets.append(("jMultiBreakpoint", sorted(requests)))
            return escape_binary(json.dumps({"results": ["OK"] * len(requests)}))

    def check_operation(self, process, operation, action):
        responder = self.server.responder
        responder.packets.clear()
        result = operation()
        self.assertTrue(responder.resumes.acquire(timeout=5))
        packets = responder.packets
        self.assertEqual(packets[0], "interrupt")
        self.assertEqual(packets[-1], "continue")
        requests = [f"{action}0,1000,1", f"{action}0,1001,1"]
        if responder.multi_breakpoint:
            self.assertEqual(packets[1:-1], [("jMultiBreakpoint", requests)])
        else:
            self.assertCountEqual(packets[1:-1], requests)
        self.assertState(process.GetState(), lldb.eStateRunning)
        return result

    def run_multisite_breakpoint_test(self, multi_breakpoint):
        responder = self.Responder(multi_breakpoint)
        self.server.responder = responder
        self.runCmd("platform select remote-linux")
        target = self.createTarget("multisite-breakpoint.yaml")
        process = self.connect(target)
        listener = self.dbg.GetListener()
        lldbutil.expect_state_changes(self, listener, process, [lldb.eStateStopped])
        self.assertSuccess(target.SetModuleLoadAddress(target.GetModuleAtIndex(0), 0))
        self.dbg.SetAsync(True)
        self.assertSuccess(process.Continue())
        self.assertTrue(responder.resumes.acquire(timeout=5))
        self.assertEqual(responder.packets, ["continue"])
        lldbutil.expect_state_changes(self, listener, process, [lldb.eStateRunning])

        breakpoint = self.check_operation(
            process, lambda: target.BreakpointCreateByRegex("^site_"), "Z"
        )
        self.assertEqual(breakpoint.GetNumResolvedLocations(), 2)
        self.check_operation(process, lambda: breakpoint.SetEnabled(False), "z")
        self.assertEqual(breakpoint.GetNumResolvedLocations(), 0)
        self.check_operation(process, lambda: breakpoint.SetEnabled(True), "Z")
        self.assertEqual(breakpoint.GetNumResolvedLocations(), 2)

    def test_multisite_breakpoint(self):
        """Check that packets for multiple sites share one inferior interruption."""
        self.run_multisite_breakpoint_test(multi_breakpoint=False)

    def test_multisite_breakpoint_multi_packet(self):
        """Check that the updates of multiple sites of a running inferior are
        sent in one jMultiBreakpoint packet."""
        self.run_multisite_breakpoint_test(multi_breakpoint=True)
