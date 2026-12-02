"""
Test breakpoint on function with abi_tags.
"""

import lldb
from typing import Dict, Set
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import VALID_TARGET, TestBase


@requireNotWindows("abi_tags is not supported")
class TestCPPBreakpointAbiTag(TestBase):
    def check_breakpoint_locations(self, target, name, expected_matches):
        bp: lldb.SBBreakpoint = target.BreakpointCreateByName(name, "a.out")

        for location in bp:
            self.assertTrue(location.IsValid(), f"Expected valid location {location}")

        actual_matches = set(location.addr.function.name for location in bp)

        self.assertSetEqual(expected_matches, actual_matches, f"breakpoint on {name}")

    def test_set_breakpoint_by_name(self):
        self.build()
        exe = self.getBuildArtifact("a.out")
        target: lldb.SBTarget = self.dbg.CreateTarget(exe)
        self.assertTrue(target, VALID_TARGET)

        test_cases: Dict[str, Set[str]] = {
            "foo": {
                "foo[abi:FOO]()",
                "StaticStruct[abi:STATIC_STRUCT]::foo[abi:FOO][abi:FOO2]()",
                "Struct[abi:STRUCT]::foo[abi:FOO]()",
                "ns::NamespaceStruct[abi:NAMESPACE_STRUCT]::foo[abi:FOO]()",
                "ns::foo[abi:NAMESPACE_FOO]()",
                "TemplateStruct[abi:TEMPLATE_STRUCT]<int>::foo[abi:FOO]()",
                "void TemplateStruct[abi:TEMPLATE_STRUCT]<int>::foo[abi:FOO_TEMPLATE]<long>(long)",
            },
            "StaticStruct::foo": {
                "StaticStruct[abi:STATIC_STRUCT]::foo[abi:FOO][abi:FOO2]()"
            },
            "Struct::foo": {"Struct[abi:STRUCT]::foo[abi:FOO]()"},
            "TemplateStruct::foo": {
                "TemplateStruct[abi:TEMPLATE_STRUCT]<int>::foo[abi:FOO]()",
                "void TemplateStruct[abi:TEMPLATE_STRUCT]<int>::foo[abi:FOO_TEMPLATE]<long>(long)",
            },
            "ns::foo": {"ns::foo[abi:NAMESPACE_FOO]()"},
            # operators
            "operator<": {
                "Struct[abi:STRUCT]::operator<(int)",
                "bool TemplateStruct[abi:TEMPLATE_STRUCT]<int>::operator<[abi:OPERATOR]<int>(int)",
            },
            "TemplateStruct::operator<<": {
                "bool TemplateStruct[abi:TEMPLATE_STRUCT]<int>::operator<<[abi:operator]<int>(int)"
            },
            "operator<<": {
                "bool TemplateStruct[abi:TEMPLATE_STRUCT]<int>::operator<<[abi:operator]<int>(int)"
            },
            "operator[]": {"Struct[abi:STRUCT]::operator[][abi:ops](int)"},
            "operator==": {
                "operator==[abi:OPERATOR](wrap_int const&, wrap_int const&)"
            },
        }

        for name, expected_matches in test_cases.items():
            with self.subTest(name=name):
                self.check_breakpoint_locations(target, name, expected_matches)
