// RUN: %clangxx_copyprof -O0 %s -o %t
// RUN: %env_copyprof_opts=must_allocate=1:obj_size_threshold=48 %run %t 2>&1 | FileCheck %s --implicit-check-not="[copyprof] Destroyed unnecessary copy"
// RUN: %clangxx_copyprof -O1 %s -o %t
// RUN: %env_copyprof_opts=must_allocate=1:obj_size_threshold=48 %run %t 2>&1 | FileCheck %s --implicit-check-not="[copyprof] Destroyed unnecessary copy"
// RUN: %clangxx_copyprof -O2 %s -o %t
// RUN: %env_copyprof_opts=must_allocate=1:obj_size_threshold=48 %run %t 2>&1 | FileCheck %s --implicit-check-not="[copyprof] Destroyed unnecessary copy"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>

struct AllocatingObject {
  // total_size is the total transitive size: sizeof(AllocatingObject) + allocated bytes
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

  AllocatingObject &operator=(const AllocatingObject &other) {
    len_ = other.len_;
    if (len_ > 0) {
      data_.reset(new char[len_]);
      std::memcpy(data_.get(), other.data_.get(), len_);
    } else {
      data_.reset();
    }
    return *this;
  }

  void TouchHeap() {
    if (len_ > 0)
      data_[0] = 1;
  }

private:
  std::unique_ptr<char[]> data_;
  size_t len_;
  // Pad to 24 bytes so size meets the default static threshold.
  size_t reserved_ = 0;
};
static_assert(sizeof(AllocatingObject) == 24);

// Exercises C heap allocator interceptors (`malloc`, `calloc`, `realloc`,
// `free`) end-to-end.
enum class CAllocKind { kMalloc, kCalloc };

struct CAllocObject {
  CAllocObject(size_t total_size, CAllocKind kind)
      : len_(total_size - sizeof(CAllocObject)), kind_(kind) {
    data_ = static_cast<char *>(kind_ == CAllocKind::kMalloc
                                    ? std::malloc(len_)
                                    : std::calloc(1, len_));
    if (kind_ == CAllocKind::kMalloc)
      std::memset(data_, 0, len_);
  }

  ~CAllocObject() { std::free(data_); }

  CAllocObject(const CAllocObject &other)
      : len_(other.len_), kind_(other.kind_) {
    data_ = static_cast<char *>(kind_ == CAllocKind::kMalloc
                                    ? std::malloc(len_)
                                    : std::calloc(1, len_));
    if (kind_ == CAllocKind::kMalloc)
      std::memcpy(data_, other.data_, len_);
  }

  CAllocObject &operator=(const CAllocObject &other) {
    len_ = other.len_;
    kind_ = other.kind_;
    data_ = static_cast<char *>(std::realloc(data_, len_));
    std::memcpy(data_, other.data_, len_);
    return *this;
  }

  char *data_ = nullptr;
  size_t len_ = 0;
  CAllocKind kind_ = CAllocKind::kMalloc;
};
static_assert(sizeof(CAllocObject) == 24);

// Large non-trivial class that does not allocate on the heap, used to verify
// `must_allocate=1` suppresses non-allocating copies above the size threshold.
struct NonAllocatingObject {
  NonAllocatingObject() {}
  ~NonAllocatingObject() {}
  NonAllocatingObject(const NonAllocatingObject &other) {
    for (int i = 0; i < 8; ++i)
      data[i] = other.data[i];
  }

  uint64_t data[8] = {};
};
static_assert(sizeof(NonAllocatingObject) == 64);

void ReportUnnecessaryCopy() {
  // With obj_size_threshold=48, objects >= 48 bytes should be reported.
  AllocatingObject small_alloc(32);
  AllocatingObject large_alloc(48);

  AllocatingObject small_copy = small_alloc;
  AllocatingObject large_copy = large_alloc;
  // CHECK: [copyprof] Destroyed unnecessary copy amounting to 48 bytes:
  // CHECK: ReportUnnecessaryCopy{{(\(\))?}} {{.*}}simple_allocation_test.cpp
}

void ReportUnnecessaryCopyAssignment() {
  AllocatingObject small_alloc(32);
  AllocatingObject large_alloc(48);

  small_alloc = large_alloc;
  // CHECK: [copyprof] Destroyed unnecessary copy amounting to 48 bytes:
  // CHECK: ReportUnnecessaryCopyAssignment{{(\(\))?}} {{.*}}simple_allocation_test.cpp
}

void NoReportTooSmall() {
  AllocatingObject tiny_alloc(28);
  AllocatingObject small_alloc(32);

  AllocatingObject tiny_copy = tiny_alloc;
  small_alloc = tiny_alloc;
}

void NoReportBelowThreshold() {
  // With obj_size_threshold=48, objects < 48 bytes must not be reported.
  AllocatingObject below_threshold(47);
  AllocatingObject copy = below_threshold;
}

void NoReportNonAllocating() {
  // Meets obj_size_threshold=48, but performs no heap allocation so
  // `must_allocate=1` must suppress the report.
  NonAllocatingObject orig;
  NonAllocatingObject copy = orig;
}

void NoReportWhenHeapModified() {
  AllocatingObject large_alloc(48);
  AllocatingObject copy = large_alloc;
  copy.TouchHeap();
}

// Tests that precise tracking reports exact byte counts.
void TestPreciseTracking() {
  AllocatingObject precise_alloc(49);
  AllocatingObject copy = precise_alloc;
  // CHECK: [copyprof] Destroyed unnecessary copy amounting to 49 bytes:
  // CHECK: TestPreciseTracking{{(\(\))?}} {{.*}}simple_allocation_test.cpp
}

void ReportMallocCopy() {
  CAllocObject orig(48, CAllocKind::kMalloc);
  CAllocObject copy = orig;
  // CHECK: [copyprof] Destroyed unnecessary copy amounting to 48 bytes:
  // CHECK: ReportMallocCopy{{(\(\))?}} {{.*}}simple_allocation_test.cpp
}

void ReportCallocCopy() {
  CAllocObject orig(48, CAllocKind::kCalloc);
  CAllocObject copy = orig;
  // CHECK: [copyprof] Destroyed unnecessary copy amounting to 48 bytes:
  // CHECK: ReportCallocCopy{{(\(\))?}} {{.*}}simple_allocation_test.cpp
}

void ReportReallocCopyAssignment() {
  CAllocObject dst(32, CAllocKind::kMalloc);
  CAllocObject src(48, CAllocKind::kMalloc);
  dst = src;
  // CHECK: [copyprof] Destroyed unnecessary copy amounting to 48 bytes:
  // CHECK: ReportReallocCopyAssignment{{(\(\))?}} {{.*}}simple_allocation_test.cpp
}

void NoReportWhenMallocHeapModified() {
  CAllocObject orig(48, CAllocKind::kMalloc);
  CAllocObject copy = orig;
  copy.data_[0] = 1;
}

int main() {
  ReportUnnecessaryCopy();
  ReportUnnecessaryCopyAssignment();
  NoReportTooSmall();
  NoReportBelowThreshold();
  NoReportNonAllocating();
  NoReportWhenHeapModified();
  TestPreciseTracking();
  ReportMallocCopy();
  ReportCallocCopy();
  ReportReallocCopyAssignment();
  NoReportWhenMallocHeapModified();

  return 0;
}
