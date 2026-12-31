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
    def test_move_ordinary_site_before_ifunc(self):
        """Restore ordinary sites before running a moved IFUNC resolver."""
        self.build()
        target, _, _, _ = lldbutil.run_to_name_breakpoint(
            self, "main", extra_images=["choice"]
        )
        module = target.FindModule(lldb.SBFileSpec("libchoice.so"))
        first = module.FindSymbol("chosen").GetStartAddress()
        second = module.FindSymbol("split_chosen").GetStartAddress()
        self.assertEqual(first.GetSection(), second.GetSection())
        segment = first.GetSection().GetParent()

        # Create the IFUNC first so that processing in list order would
        # execute its resolver while the ordinary site is still missing.
        indirect = target.BreakpointCreateByName("chosen", "libchoice.so")
        ordinary = target.BreakpointCreateBySBAddress(
            module.FindSymbol("implementation").GetStartAddress()
        )
        self.assertEqual(indirect.GetNumResolvedLocations(), 1)
        self.assertEqual(ordinary.GetNumResolvedLocations(), 1)

        listener = lldb.SBListener("breakpoint changes")
        mask = lldb.SBTarget.eBroadcastBitBreakpointChanged
        self.assertEqual(target.GetBroadcaster().AddListener(listener, mask), mask)

        # Slide the first IFUNC to the address of the second resolver.
        slide = second.GetFileAddress() - first.GetFileAddress()
        base = segment.GetLoadAddress(target)
        self.assertSuccess(target.SetSectionLoadAddress(segment, base + slide))
        event = lldb.SBEvent()
        for bp in (ordinary, indirect):
            self.assertTrue(listener.GetNextEvent(event))
            self.assertEqual(
                lldb.SBBreakpoint.GetBreakpointEventTypeFromEvent(event),
                lldb.eBreakpointEventTypeLocationsResolved,
            )
            changed = lldb.SBBreakpoint.GetBreakpointFromEvent(event)
            self.assertEqual(changed.GetID(), bp.GetID())
        self.assertFalse(listener.GetNextEvent(event))
        target.GetBroadcaster().RemoveListener(listener, mask)

    @no_debug_info_test
    def test_clear_last_section_in_other_module(self):
        """The resolver stays loaded when its implementation's module unloads."""
        self.build()
        target, _, _, _ = lldbutil.run_to_name_breakpoint(
            self, "main", extra_images=["choice"]
        )
        exe = target.GetModuleAtIndex(0)
        text = exe.FindSection(".text")
        base = text.GetLoadAddress(target)
        self.assertNotEqual(base, lldb.LLDB_INVALID_ADDRESS)
        self.assertSuccess(target.ClearModuleLoadAddress(exe))
        self.assertSuccess(target.SetSectionLoadAddress(text, base))
        bp = target.BreakpointCreateByName("external_chosen", "libchoice.so")
        self.assertEqual(bp.GetNumResolvedLocations(), 1)

        self.assertSuccess(target.ClearSectionLoadAddress(text))
        self.assertFalse(target.IsLoaded(exe))
        self.assertEqual(bp.GetNumLocations(), 1)
        self.assertEqual(bp.GetNumResolvedLocations(), 0)

    @no_debug_info_test
    def test_clear_indirect_target_section(self):
        """Clear the implementation's own mapping while the resolver stays loaded."""
        self._check_indirect_target_unload(clear_parent=False)

    @no_debug_info_test
    def test_clear_parent_unloads_indirect_target_section(self):
        """Only the resolver has a fallback when the parent is unloaded."""
        self._check_indirect_target_unload(clear_parent=True)

    @no_debug_info_test
    def test_move_indirect_target_section(self):
        """Moving the implementation must not reinstall its cached address."""
        self._check_indirect_target_unload(clear_parent=False, move_impl=True)

    def _check_indirect_target_unload(self, clear_parent, move_impl=False):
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

        if move_impl:
            new_base = impl_base + 0x100000
            self.assertSuccess(target.SetSectionLoadAddress(impl, new_base))
            self.assertEqual(impl.GetLoadAddress(target), new_base)
        else:
            self.assertSuccess(
                target.ClearSectionLoadAddress(segment if clear_parent else impl)
            )
            self.assertEqual(impl.GetLoadAddress(target), lldb.LLDB_INVALID_ADDRESS)
        self.assertTrue(target.IsLoaded(module))
        self.assertEqual(text.GetLoadAddress(target), text_base)
        self.assertEqual(bp.GetNumResolvedLocations(), 0)
        events = self._collect_bp_events(listener, bp.GetID())
        target.GetBroadcaster().RemoveListener(listener, mask)
        self.assertEqual(events, [lldb.eBreakpointEventTypeLocationsRemoved])
