// __llvm_profile_filename names the file that the profiling runtime writes.
// BPF has no profiling runtime, so it is not emitted there.

// RUN: %clang_cc1 -triple bpf -debug-info-kind=limited -main-file-name bpf-profile-filename.c %s -o - -emit-llvm -fprofile-instrument=clang -fprofile-instrument-path=foo.profraw | FileCheck %s --check-prefix=BPF --implicit-check-not=__llvm_profile_filename
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -main-file-name bpf-profile-filename.c %s -o - -emit-llvm -fprofile-instrument=clang -fprofile-instrument-path=foo.profraw | FileCheck %s --check-prefix=X86

// BPF: @__profc_main =
// X86: @__llvm_profile_filename = {{.*}} c"foo.profraw\00"

int main(void) {
  return 0;
}
