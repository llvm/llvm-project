"""
Marker protocols don't exist at runtime, so an existential composed of them has
the layout of the same existential without them: one that loses a
class-constrained marker protocol stays class-constrained, and one left with
just a superclass is that class. Embedded Swift has no reflection metadata, so
LLDB works these types out from DWARF alone and has to leave the marker
protocols out itself.
"""

import lldb
import lldbsuite.test.lldbutil as lldbutil
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestSwiftEmbeddedMarkerCompositions(TestBase):
    NO_DEBUG_INFO_TESTCASE = True

    def check_s(self, valobj):
        lldbutil.check_variable(self, valobj, use_dynamic=True, typename="a.S")
        s = valobj.GetDynamicValue(lldb.eDynamicCanRunTarget)
        lldbutil.check_variable(self, s.GetChildMemberWithName("x"), value="1")

    def check_c(self, valobj):
        lldbutil.check_variable(self, valobj, use_dynamic=True, typename="a.C")
        c = valobj.GetDynamicValue(lldb.eDynamicCanRunTarget)
        base = c.GetChildAtIndex(0)
        lldbutil.check_variable(self, base, typename="a.Base")
        lldbutil.check_variable(self, base.GetChildMemberWithName("b"), value="5")
        lldbutil.check_variable(self, c.GetChildMemberWithName("y"), value="2")

    @skipUnlessDarwin
    @swiftTest
    @skipUnlessEmbeddedSwift
    def test(self):
        self.build()
        self.runCmd("setting set symbols.swift-enable-ast-context false")
        _, _, thread, _ = lldbutil.run_to_source_breakpoint(
            self, "break here", lldb.SBFileSpec("main.swift")
        )
        frame = thread.GetFrameAtIndex(0)

        # A field's static type is its declared type without marker protocols.
        variables = [
            ("twoMarkers", "Any", self.check_s),
            ("classBound", "Swift.AnyObject", self.check_c),
            ("classBoundMarker", "Swift.AnyObject", self.check_c),
            ("classBoundMarkerAndProtocol", "a.P & Swift.AnyObject", self.check_c),
            ("classBoundMarkerAndMarker", "Swift.AnyObject", self.check_c),
            ("superclassAndMarker", "a.Base", self.check_c),
            ("markerAndProtocol", "a.P", self.check_s),
        ]
        fields = frame.FindVariable("fields")
        for name, field_typename, check in variables:
            check(frame.FindVariable(name))
            field = fields.GetChildMemberWithName(name)
            lldbutil.check_variable(self, field, typename=field_typename)
            check(field)
