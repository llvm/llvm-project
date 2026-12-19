// __llvm_profile_filename names the file that the profiling runtime writes.
// BPF has no profiling runtime, so it is not emitted there.

// RUN: %clang_cc1 -triple bpf -debug-info-kind=limited -main-file-name bpf.c %s -o - -emit-llvm -fprofile-instrument=clang -fprofile-instrument-path=foo.profraw | FileCheck %s --check-prefix=BPF --implicit-check-not=__llvm_profile_filename
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -main-file-name bpf.c %s -o - -emit-llvm -fprofile-instrument=clang -fprofile-instrument-path=foo.profraw | FileCheck %s --check-prefix=X86

// BPF: @__profc_main =
// X86: @__llvm_profile_filename = {{.*}} c"foo.profraw\00"

// Single-byte coverage is not supported on BPF.

// RUN: not %clang_cc1 -triple bpf -debug-info-kind=limited -main-file-name bpf.c %s -o /dev/null -emit-llvm -fprofile-instrument=clang -mllvm -enable-single-byte-coverage 2>&1 | FileCheck %s --check-prefix=SINGLE-BYTE
// SINGLE-BYTE: error: option '-single-byte-coverage' cannot be specified on this target

int main(void) {
  return 0;
}
