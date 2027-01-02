"""
Tests parsing class template specializations that differ only in a
pointer-to-member non-type template argument.
"""

import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil


class TestCase(TestBase):
    @skipIf(debug_info=no_match(["dwarf", "dwo", "dsym", "gmodules"]))
    def test_dwarf(self):
        self.build()
        target = self.dbg.CreateTarget(self.getBuildArtifact("a.out"))

        # FIXME: LLDB doesn't support pointer-to-member non-type template
        # arguments and parses them as type arguments of the member pointer
        # type. This should be 'traits<&S::a>' with a declaration argument.
        t1 = target.FindFirstGlobalVariable("t1")
        self.assertTrue(t1.IsValid())
        t1_type = t1.GetType()
        self.assertEqual(t1_type.GetName(), "traits<int S::*>")
        self.assertEqual(t1_type.GetNumberOfTemplateArguments(), 1)
        self.assertEqual(
            t1_type.GetTemplateArgumentKind(0), lldb.eTemplateArgumentKindType
        )
        self.assertEqual(t1_type.GetTemplateArgumentType(0).GetName(), "int S::*")
        self.expect("target variable t1", substrs=["(traits<int S::*>) t1", "v = 0"])

        # FIXME: As both specializations end up with identical template
        # arguments, LLDB considers the second one a duplicate and fails to
        # create a type for it. This should be 'traits<&S::b>'.
        t2 = target.FindFirstGlobalVariable("t2")
        self.assertTrue(t2.IsValid())
        self.assertFalse(t2.GetType().IsValid())
        self.expect(
            "target variable t2", substrs=["invalid type: cannot determine size"]
        )

    @skipIf(debug_info=no_match(["pdb"]))
    def test_pdb(self):
        self.build()
        target = self.dbg.CreateTarget(self.getBuildArtifact("a.out"))

        # CodeView names the specializations after the member offset, so both
        # get distinct types.
        t1 = target.FindFirstGlobalVariable("t1")
        self.assertTrue(t1.IsValid())
        self.assertEqual(t1.GetType().GetName(), "traits<0>")
        self.expect("target variable t1", substrs=["(traits<0>) t1", "v = 0"])

        t2 = target.FindFirstGlobalVariable("t2")
        self.assertTrue(t2.IsValid())
        self.assertEqual(t2.GetType().GetName(), "traits<4>")
        self.expect("target variable t2", substrs=["(traits<4>) t2", "v = 0"])
