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

// 2. function template. %undo path.
template<typename T> T fsTriple(T x) { return x + x + x; }
template<> int fsTriple(int x) { return x + x; }
%undo
auto fs1 = printf("fs1=%d\n", fsTriple<int>(3));
%undo
// CHECK: fs1=9
template<> int fsTriple(int x) { return x + x; }
auto fs2 = printf("fs2=%d\n", fsTriple<int>(3));
// CHECK: fs2=6

// Same, automatic-rollback path.
template<typename T> auto fsQuad(T x) { return x * 4; }
template<> int fsQuad(int x) { return x; } auto fs3 = printf("fs3=%d\n", fsQuad(2)) + does_not_exist_fs3;
auto fs4 = printf("fs4=%d\n", fsQuad(6));
// CHECK: fs4=24

// 3. var template. %undo path.
template<typename T> T veLimit = T(10);
template<> int veLimit<int> = 1;
auto vs1 = printf("vsA=%d\n", veLimit<int>);
%undo
%undo
auto vs2 = printf("vsB=%d\n", veLimit<int>);
// CHECK: vsA=1
// CHECK: vsB=10

// automatic-rollback path.
template<> double veLimit<double> = 1.5; auto vs3 = printf("vsC=%.1f\n", veLimit<double>) + does_not_exist_vs1;
template<> double veLimit<double> = 2.5;
auto vs4 = printf("vsD=%.1f\n", veLimit<double>);
%undo
%undo
auto vs4 = printf("vsE=%.1f\n", veLimit<double>);
// CHECK: vsD=2.5
// CHECK: vsE=10.0

%quit