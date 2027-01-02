// RUN: %clang_cc1 -x c++ -E %s -o %t.ii
// RUN: not %clang_cc1 -x c++ -fsyntax-only %t.ii 2>&1 | FileCheck %s

const char* s = R"(a
b)";
int x = undefined_name;
// CHECK: :[[@LINE-1]]:9: error: use of undeclared identifier 'undefined_name'

void GH122070()
{
    const char * s;
    s = R"(Line 1.
  Line 2.)";
    s = R"(Line 1.\
  Line 2.)";
    foobar;
    // CHECK: :[[@LINE-1]]:5: error: use of undeclared identifier 'foobar'
    return;
}
__LINE__
// CHECK: :[[@LINE-1]]:1: error: expected unqualified-id
