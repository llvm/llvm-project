// REQUIRES: host-supports-jit
// RUN: cat %s | clang-repl | FileCheck %s
//
// Test rollback of SpecializationAdded.
//
// After each rollback, add a specialization to verify that
// the previous specialization was properly removed.

extern "C" int printf(const char *, ...);

// SpecializationAdded: rollback using %undo.
template<typename T> struct TplTagA { static const char* name() { return "generic1"; } };
auto ta1 = printf("taA=%s\n", TplTagA<int>::name());
%undo
template<> struct TplTagA<int> { static const char* name() { return "a-v1"; } };
auto ta2 = printf("taB=%s\n", TplTagA<int>::name());

// SpecializationAdded: automatic rollback after a Sema error.
auto ta3 = printf("taC=%s\n", TplTagA<double>::name()) + does_not_exist_ta1;
template<> struct TplTagA<double> { static const char* name() { return "a-v2d"; } };
auto ta4 = printf("taD=%s\n", TplTagA<double>::name());

// CHECK: taA=generic1
// CHECK: taB=a-v1
// CHECK: taD=a-v2d

%quit
