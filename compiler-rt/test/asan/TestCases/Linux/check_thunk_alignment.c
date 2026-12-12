// Verify x86-64 __asan_check_* thunks are aligned to 32 B (8/16-byte) or
// 64 B (1/2/4-byte) and fit within their alignment.
//
// REQUIRES: x86_64-target-arch, shadow-scale-3
// On Android %t is a wrapper script (android_run.py), so llvm-nm fails.
// UNSUPPORTED: android
//
// RUN: %clang_asan -Wl,--no-gc-sections %s -o %t
// RUN: llvm-nm -S %t > %t.nm
// RUN: FileCheck %s --input-file=%t.nm --check-prefix=ALIGN32 \
// RUN:   --implicit-check-not='{{__asan_check_(load|store)_add_(8|16)_}}'
// RUN: FileCheck %s --input-file=%t.nm --check-prefix=ALIGN64 \
// RUN:   --implicit-check-not='{{__asan_check_(load|store)_add_[124]_}}'
//
// ALIGN32-COUNT-52: {{[02468ace]0 0+(1[0-9a-f]|20) [tT]}} __asan_check_{{load|store}}_add_{{8|16}}_
// ALIGN64-COUNT-78: {{[048c]0 0+([1-3][0-9a-f]|40) [tT]}} __asan_check_{{load|store}}_add_{{[124]}}_

int main() { return 0; }
