// Verifies that `report_output_file` writes a raw binary CopyProf profile
// instead of reporting to stderr, and terminates on an unwritable path.
// Detailed binary layout checks live in copyprof_file_backend_test.cpp.
//
// RUN: rm -f %t.report.*
// RUN: %clangxx_copyprof -O0 %s -o %t
// RUN: %env_copyprof_opts=obj_size_threshold=47:report_output_file=%t.report %run %t 2>&1 | FileCheck %s --check-prefix=STDERR --allow-empty
// RUN: ls %t.report.*.copyprof | count 1
// RUN: od -An -t x1 -N 8 %t.report.*.copyprof | FileCheck %s --check-prefix=MAGIC
// Byte offset 32 is `Header::NumReports`.
// RUN: od -An -t u8 -j 32 -N 8 %t.report.*.copyprof | FileCheck %s --check-prefix=COUNT
// RUN: rm -f %t.report.*
// RUN: %env_copyprof_opts=obj_size_threshold=47:report_output_file=/dev/null/INVALID not %run %t 2>&1 | FileCheck %s --check-prefix=ERR

#include <cstddef>
#include <cstring>
#include <memory>

// Simple class to trigger CopyProf reports.
struct AllocatingObject {
  // `total_size` is the transitive size: sizeof(AllocatingObject) + heap bytes.
  explicit AllocatingObject(size_t total_size)
      : len_(total_size > sizeof(AllocatingObject)
                 ? total_size - sizeof(AllocatingObject)
                 : 0) {
    if (len_ > 0) {
      data_.reset(new char[len_]);
      std::memset(data_.get(), 0, len_);
    }
  }

  AllocatingObject(const AllocatingObject &other) : len_(other.len_) {
    if (len_ > 0) {
      data_.reset(new char[len_]);
      std::memcpy(data_.get(), other.data_.get(), len_);
    }
  }

private:
  std::unique_ptr<char[]> data_;
  size_t len_;
  // Pad to 24 bytes so size is above the default static threshold.
  [[maybe_unused]] size_t reserved_ = 0;
};
static_assert(sizeof(AllocatingObject) == 24);

void TriggerReport() {
  AllocatingObject large_alloc(48);
  AllocatingObject copy = large_alloc;
  // Verify that reports are not printed to stderr when report_output_file is
  // set.
  // STDERR-NOT: [copyprof]
  // STDERR-NOT: CopyProf:
}

// MAGIC: 81 72 66 6f 72 70 63 ff
// COUNT: {{^[[:space:]]*1$}}

// ERR: CopyProf: ERROR: failed to open profile file '/dev/null/INVALID.
// ERR-NOT: [copyprof] Destroyed unnecessary copy

int main() {
  TriggerReport();
  return 0;
}
