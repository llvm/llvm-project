import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil


class TestCase(TestBase):
    def test(self):
        """
        Tests parsing class template specializations that differ only in a
        pointer-to-member non-type template argument.
        """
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
