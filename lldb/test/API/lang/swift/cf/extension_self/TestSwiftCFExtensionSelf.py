"""
Test expression evaluation in an extension method of a Core Foundation type.

CF types such as CVPixelBuffer are imported by the Swift compiler as classes,
even though their clang type is a pointer to an opaque struct. Expressions in
their methods must therefore not be wrapped in a `mutating` function, while
their values are still presented as the pointers they are.
"""

import lldb
from lldbsuite.test.lldbtest import *
from lldbsuite.test.decorators import *
import lldbsuite.test.lldbutil as lldbutil


class TestCase(TestBase):
    def run_to_breakpoint(self):
        self.build()
        _, _, thread, _ = lldbutil.run_to_source_breakpoint(
            self, "break here", lldb.SBFileSpec("main.swift")
        )
        # Swift type validation fails in IsPossibleDynamicType rdar://109611675
        self.runCmd("settings set symbols.swift-validate-typesystem false")
        address = thread.frames[0].FindVariable("address").GetValueAsUnsigned()
        self.assertNotEqual(address, 0)
        return thread, "0x%016x" % address

    @requireNotEmbeddedSwift
    @swiftClangImporterTest
    @requireObjCFoundation
    def test(self):
        thread, address = self.run_to_breakpoint()
        self.expect_expr("self", result_type="CVBufferRef", result_value=address)
        frame, caller = thread.frames[0], thread.frames[1]
        for dynamic in [lldb.eNoDynamicValues, lldb.eDynamicDontRunTarget]:
            ValueCheck(type="CVBufferRef", value=address).check_value(
                self, frame.FindVariable("self", dynamic)
            )
            ValueCheck(type="CVPixelBufferRef", value=address).check_value(
                self, caller.FindVariable("b", dynamic)
            )

    @requireNotEmbeddedSwift
    @swiftClangImporterTest
    @requireObjCFoundation
    @skipIf(swift_module_importer="noclang")
    def test_type_in_expression(self):
        _, address = self.run_to_breakpoint()
        self.expect_expr(
            "let local: CVPixelBuffer = self; local",
            result_type="CVPixelBufferRef",
            result_value=address,
        )
