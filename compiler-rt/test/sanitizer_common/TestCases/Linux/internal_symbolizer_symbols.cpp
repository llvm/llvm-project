// Check that the internal symbolizer exports only its API, and has no undefined
// symbols, which can be functions intercepted by sanitizers.

// All runtimes contain the same object, so it is enough to check one of them.
// REQUIRES: internal_symbolizer, asan

// RUN: %clang -print-runtime-dir | tr -d '\n' > %t.dir
// RUN: llvm-nm -f posix -g %{readfile:%t.dir}/libclang_rt.asan.a | FileCheck %s

// CHECK: {{^}}RTSanitizerCommonSymbolizerInternal
// CHECK-NEXT: __sanitizer_symbolize_code T
// CHECK-NEXT: __sanitizer_symbolize_data T
// CHECK-NEXT: __sanitizer_symbolize_demangle T
// CHECK-NEXT: __sanitizer_symbolize_flush T
// CHECK-NEXT: __sanitizer_symbolize_frame T
// CHECK-NEXT: __sanitizer_symbolize_set_demangle T
// CHECK-NEXT: __sanitizer_symbolize_set_inline_frames T
// CHECK-EMPTY:
