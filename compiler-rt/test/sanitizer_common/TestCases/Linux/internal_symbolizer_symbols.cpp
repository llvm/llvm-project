// Check that the internal symbolizer has exactly the expected global symbols.
// New undefined symbols can be functions intercepted by sanitizers. If some are
// not needed anymore, remove them from the list.

// All runtimes contain the same object, so it is enough to check one of them.
// REQUIRES: internal_symbolizer, asan

// RUN: rm -rf %t && split-file %s %t
// RUN: %clang -print-runtime-dir | tr -d '\n' > %t/dir
// RUN: llvm-nm -f posix -g %{readfile:%t/dir}/libclang_rt.asan.a > %t/nm
// RUN: sed -n '/^RTSanitizerCommonSymbolizerInternal/,/^$/p' %t/nm > %t/object
// RUN: grep ' ' %t/object | cut -f 1,2 -d ' ' > %t/symbols
// RUN: %if target-is-x86_64 %{ diff %t/expected %t/symbols %}
// FIXME: Make it exact on AArch64.
// RUN: %if target-is-aarch64 %{ not grep -vxFf %t/expected %t/symbols %}

// clang-format off
//--- expected
__sanitizer_symbolize_code T
__sanitizer_symbolize_data T
__sanitizer_symbolize_demangle T
__sanitizer_symbolize_flush T
__sanitizer_symbolize_frame T
__sanitizer_symbolize_set_demangle T
__sanitizer_symbolize_set_inline_frames T
free U
malloc U
realloc U
