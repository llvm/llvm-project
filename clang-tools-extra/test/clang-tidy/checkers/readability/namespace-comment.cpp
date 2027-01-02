// RUN: %check_clang_tidy %s readability-namespace-comment %t

namespace n1 {
void f();
// CHECK-MESSAGES: :[[@LINE+2]]:1: warning: namespace 'n1' not terminated with a closing comment [readability-namespace-comment]
// CHECK-MESSAGES: :[[@LINE-3]]:11: note: namespace 'n1' starts here
}
// CHECK-FIXES: } // namespace n1

namespace {
void f();
// CHECK-MESSAGES: :[[@LINE+2]]:1: warning: anonymous namespace not terminated with a closing comment [readability-namespace-comment]
// CHECK-MESSAGES: :[[@LINE-3]]:11: note: anonymous namespace starts here
}
// CHECK-FIXES: } // namespace

namespace n2 {
void f();
} // namespace n3
// CHECK-MESSAGES: :[[@LINE-1]]:2: warning: namespace 'n2' ends with a comment that refers to a wrong namespace 'n3' [readability-namespace-comment]
// CHECK-MESSAGES: :[[@LINE-4]]:11: note: namespace 'n2' starts here
// CHECK-FIXES: } // namespace n2

namespace n4 {
void f();
} // namespace n4

// Namespaces on a single line are exempt by default.
namespace n5 { void f(); }
