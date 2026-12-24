import lldb
from lldbsuite.test import lldbutil
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import TestBase


@skipIfTargetDoesNotSupportSharedLibraries()
class TestIFuncSectionUnload(TestBase):
    @skipIf(oslist=no_match(["linux"]))
    @no_debug_info_test
    def test_clear_shadowed_mapping(self):
        """An unchanged IFUNC resolver must keep its implementation site."""
        self.build()
        target, process, _, _ = lldbutil.run_to_name_breakpoint(
            self, "main", extra_images=["choice"]
        )
        module = target.FindModule(lldb.SBFileSpec("libchoice.so"))
        text = module.FindSection(".text")
        self.assertTrue(text.GetParent().IsValid())
        base = text.GetLoadAddress(target)
        self.assertNotEqual(base, lldb.LLDB_INVALID_ADDRESS)
        self.assertSuccess(target.SetSectionLoadAddress(text, 0x10000))
        self.assertEqual(text.GetLoadAddress(target), base)

        bp = target.BreakpointCreateByName("chosen", "libchoice.so")
        self.assertEqual(bp.GetNumResolvedLocations(), 1)
        self.assertEqual(bp.GetLocationAtIndex(0).GetAddress().GetSection(), text)
        listener = lldb.SBListener("breakpoint changes")
        mask = lldb.SBTarget.eBroadcastBitBreakpointChanged
        self.assertEqual(target.GetBroadcaster().AddListener(listener, mask), mask)

        # The parent still supplies the same address, so the implementation
        # site should stay in place without a second LocationsResolved event.
        self.assertSuccess(target.ClearSectionLoadAddress(text))
        self.assertEqual(text.GetLoadAddress(target), base)
        event = lldb.SBEvent()
        events = []
        while listener.GetNextEvent(event):
            if lldb.SBBreakpoint.GetBreakpointFromEvent(event).GetID() == bp.GetID():
                events.append(lldbutil.get_description(event))
        target.GetBroadcaster().RemoveListener(listener, mask)
        self.assertEqual(events, [])
        threads = lldbutil.continue_to_breakpoint(process, bp)
        self.assertEqual(len(threads), 1)
        self.assertEqual(
            threads[0].GetFrameAtIndex(0).GetFunctionName(), "implementation"
        )
