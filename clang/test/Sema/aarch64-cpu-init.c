// RUN: %clang_cc1 -fsyntax-only -triple aarch64-linux-gnu -verify=linux %s
// RUN: %clang_cc1 -fsyntax-only -triple arm64-apple-macosx -verify=darwin %s
// RUN: %clang_cc1 -fsyntax-only -triple arm64-apple-ios -verify=darwin %s

// darwin-no-diagnostics

void test_cpu_init(void) {
  // linux-error@+1 {{builtin is not supported on this target}}
  __builtin_cpu_init();
}
