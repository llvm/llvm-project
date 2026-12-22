// End-to-end test verifying that `llvm-profdata show --copyprof` parses and
// symbolizes a raw profile written by the CopyProf runtime's file backend.
//
// RUN: rm -f %t.report.*
// RUN: %clangxx_copyprof -O0 -g -Wl,--build-id %s -o %t
// RUN: %env_copyprof_opts=must_allocate=0:obj_size_threshold=24:report_output_file=%t.report %run %t
// RUN: llvm-profdata show --copyprof --copyprof-demangle --profiled-binary=%t %t.report.*.copyprof | FileCheck %s --implicit-check-not="CopyNumBytes:"
//
// RUN: rm -f %t.report.*
// RUN: %clangxx_copyprof -O1 -g -Wl,--build-id %s -o %t
// RUN: %env_copyprof_opts=must_allocate=0:obj_size_threshold=24:report_output_file=%t.report %run %t
// RUN: llvm-profdata show --copyprof --copyprof-demangle --profiled-binary=%t %t.report.*.copyprof | FileCheck %s --implicit-check-not="CopyNumBytes:"

#include <cstdint>

namespace demo {

// Sized above both the static and runtime thresholds so copies are reported.
struct CopyableObject {
  CopyableObject() {}
  ~CopyableObject() {}
  CopyableObject(const CopyableObject &other) {
    for (int i = 0; i < 4; ++i)
      data[i] = other.data[i];
  }

  uint64_t data[4] = {1, 2, 3, 4};
};
static_assert(sizeof(CopyableObject) == 32);

__attribute__((always_inline)) inline void
InlinedCopy(const CopyableObject &src) {
  CopyableObject copy = src;
}

__attribute__((noinline)) void TriggerReport() {
  CopyableObject orig;
  InlinedCopy(orig);
}

} // namespace demo

// CHECK:      ---
// CHECK-NEXT: CopyProfProfile:
// CHECK-NEXT:   Reports:
// CHECK-NEXT:     - CopyNumBytes: 32
// CHECK-NEXT:       CallStack:
// CHECK:              - SymbolName: 'demo::InlinedCopy(demo::CopyableObject const&)'
// CHECK-NEXT:           FileName: {{.*}}profdata_show_test.cpp
// CHECK-NEXT:           Line: {{[0-9]+}}
// CHECK-NEXT:           Column: {{[0-9]+}}
// CHECK-NEXT:           Inline: true
// CHECK-NEXT:         - SymbolName: 'demo::TriggerReport()'
// CHECK-NEXT:           FileName: {{.*}}profdata_show_test.cpp
// CHECK-NEXT:           Line: {{[0-9]+}}
// CHECK-NEXT:           Column: {{[0-9]+}}
// CHECK-NEXT:           Inline: false
// CHECK:              - SymbolName: main
// CHECK-NEXT:           FileName: {{.*}}profdata_show_test.cpp
// CHECK:      ...

int main() {
  demo::TriggerReport();
  return 0;
}
