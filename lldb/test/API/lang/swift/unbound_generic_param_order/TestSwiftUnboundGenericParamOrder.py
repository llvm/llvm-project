import lldb
from lldbsuite.test.lldbtest import *
from lldbsuite.test.decorators import *
import lldbsuite.test.lldbutil as lldbutil


class TestSwiftUnboundGenericParamOrder(TestBase):
    @requireNotEmbeddedSwift
    @swiftTest
    def test_canonical_metadata_order(self):
        """Sanity check: the metadata is listed in signature order."""
        self.build()
        lldbutil.run_to_source_breakpoint(
            self, "break in touch", lldb.SBFileSpec("main.swift")
        )
        self.expect("expression --bind-generic-types false -- value", substrs=["42"])

    @requireNotEmbeddedSwift
    @swiftTest
    def test_metadata_out_of_order(self):
        """The context's generic parameters are passed to the expression in
        signature order, regardless of the order the frame lists their
        metadata in."""
        self.build()
        lldbutil.run_to_source_breakpoint(
            self, "break in update", lldb.SBFileSpec("main.swift")
        )
        self.expect("expression --bind-generic-types false -- value", substrs=["42"])
        self.expect("expression --bind-generic-types false -- c", substrs=["1.5"])

    @requireNotEmbeddedSwift
    @swiftTest
    def test_metadata_out_of_order_struct(self):
        """Same as test_metadata_out_of_order, with a mutating method."""
        self.build()
        lldbutil.run_to_source_breakpoint(
            self, "break in struct update", lldb.SBFileSpec("main.swift")
        )
        self.expect("expression --bind-generic-types false -- value", substrs=["23"])
        self.expect("expression --bind-generic-types false -- c", substrs=["2.5"])
