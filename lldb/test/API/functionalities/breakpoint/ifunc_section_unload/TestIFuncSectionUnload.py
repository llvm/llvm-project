import lldb
from lldbsuite.test import lldbutil
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import TestBase


@skipIf(oslist=no_match(["linux"]))
class TestIFuncSectionUnload(TestBase):
    def _collect_bp_events(self, listener, bp_id):
        event = lldb.SBEvent()
        events = []
        while listener.GetNextEvent(event):
            if lldb.SBBreakpoint.GetBreakpointFromEvent(event).GetID() == bp_id:
                events.append(lldb.SBBreakpoint.GetBreakpointEventTypeFromEvent(event))
        return events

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
        shadow_addr = 0x1000
        self.assertFalse(target.ResolveLoadAddress(shadow_addr).GetSection().IsValid())
        self.assertSuccess(target.SetSectionLoadAddress(text, shadow_addr))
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
        events = self._collect_bp_events(listener, bp.GetID())
        target.GetBroadcaster().RemoveListener(listener, mask)
        self.assertEqual(events, [])
        threads = lldbutil.continue_to_breakpoint(process, bp)
        self.assertEqual(len(threads), 1)
        self.assertEqual(
            threads[0].GetFrameAtIndex(0).GetFunctionName(), "implementation"
        )

    @no_debug_info_test
    def test_clear_indirect_target_section(self):
        """Clear the implementation's own mapping while the resolver stays loaded."""
        self._check_indirect_target_unload(clear_parent=False)

    @no_debug_info_test
    def test_clear_parent_unloads_indirect_target_section(self):
        """Only the resolver has a fallback when the parent is unloaded."""
        self._check_indirect_target_unload(clear_parent=True)

    def _check_indirect_target_unload(self, clear_parent):
        self.build()
        target, _, _, _ = lldbutil.run_to_name_breakpoint(
            self, "main", extra_images=["choice"]
        )
        module = target.FindModule(lldb.SBFileSpec("libchoice.so"))
        text = module.FindSection(".text")
        impl = module.FindSection("ifunc_impl")
        self.assertTrue(text.IsValid())
        self.assertTrue(impl.IsValid())
        self.assertNotEqual(text, impl)
        segment = text.GetParent()
        self.assertTrue(segment.IsValid())

        text_base = text.GetLoadAddress(target)
        impl_base = impl.GetLoadAddress(target)
        self.assertNotEqual(text_base, lldb.LLDB_INVALID_ADDRESS)
        self.assertNotEqual(impl_base, lldb.LLDB_INVALID_ADDRESS)
        self.assertEqual(impl.GetParent(), segment)
        self.assertSuccess(target.SetSectionLoadAddress(text, text_base))
        if not clear_parent:
            self.assertSuccess(target.SetSectionLoadAddress(impl, impl_base))
            self.assertSuccess(target.ClearSectionLoadAddress(segment))
        self.assertEqual(text.GetLoadAddress(target), text_base)
        self.assertEqual(impl.GetLoadAddress(target), impl_base)

        bp = target.BreakpointCreateByName("split_chosen", "libchoice.so")
        self.assertEqual(bp.GetNumResolvedLocations(), 1)
        self.assertEqual(bp.GetLocationAtIndex(0).GetAddress().GetSection(), text)
        listener = lldb.SBListener("breakpoint changes")
        mask = lldb.SBTarget.eBroadcastBitBreakpointChanged
        self.assertEqual(target.GetBroadcaster().AddListener(listener, mask), mask)

        self.assertSuccess(
            target.ClearSectionLoadAddress(segment if clear_parent else impl)
        )
        self.assertTrue(target.IsLoaded(module))
        self.assertEqual(text.GetLoadAddress(target), text_base)
        self.assertEqual(impl.GetLoadAddress(target), lldb.LLDB_INVALID_ADDRESS)
        self.assertEqual(bp.GetNumResolvedLocations(), 0)
        events = self._collect_bp_events(listener, bp.GetID())
        target.GetBroadcaster().RemoveListener(listener, mask)
        self.assertEqual(events, [lldb.eBreakpointEventTypeLocationsRemoved])
