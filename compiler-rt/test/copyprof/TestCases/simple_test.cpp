// RUN: %clangxx_copyprof -O0 -fcopyprof-static-size-threshold=24 %s -o %t
// RUN: %env_copyprof_opts=must_allocate=0:obj_size_threshold=16 %run %t 2>&1 | FileCheck %s --implicit-check-not="[copyprof] Destroyed unnecessary copy"
// RUN: %clangxx_copyprof -O1 -fcopyprof-static-size-threshold=24 %s -o %t
// RUN: %env_copyprof_opts=must_allocate=0:obj_size_threshold=16 %run %t 2>&1 | FileCheck %s --implicit-check-not="[copyprof] Destroyed unnecessary copy"
// RUN: %clangxx_copyprof -O2 -fcopyprof-static-size-threshold=24 %s -o %t
// RUN: %env_copyprof_opts=must_allocate=0:obj_size_threshold=16 %run %t 2>&1 | FileCheck %s --implicit-check-not="[copyprof] Destroyed unnecessary copy"

#include <cstdint>
#include <cstring>
#include <utility>

void DoNotOptimize(void *ptr) {
  __asm__ __volatile__("" : : "r"(ptr) : "memory");
}

// Non-trivial type sized between the runtime threshold (16) and the static
// instrumentation threshold (24). The compiler must skip instrumenting it, so
// copies of it are never reported.
struct SmallObject {
  SmallObject() {}
  ~SmallObject() {}
  SmallObject(const SmallObject &other) {
    for (int i = 0; i < 5; ++i)
      data[i] = other.data[i];
  }
  SmallObject &operator=(const SmallObject &other) {
    for (int i = 0; i < 5; ++i)
      data[i] = other.data[i];
    return *this;
  }

  int data[5] = {};
};
static_assert(sizeof(SmallObject) == 20);

void NoReportTooSmall() {
  SmallObject t1;
  SmallObject t2 = t1;

  SmallObject t3;
  t3 = t1;
}

// Non-trivial type that exceeds both, the static instrumentation threshold (24)
// as well as the runtime reporting threshold (16), so unmodified copies are
// reported.
struct LargeObject {
  LargeObject() {}
  ~LargeObject() {}
  LargeObject(const LargeObject &other) {
    for (int i = 0; i < 3; ++i)
      data[i] = other.data[i];
  }
  LargeObject &operator=(const LargeObject &other) {
    for (int i = 0; i < 3; ++i)
      data[i] = other.data[i];
    return *this;
  }
  LargeObject(LargeObject &&other) {
    for (int i = 0; i < 3; ++i)
      data[i] = other.data[i];
  }
  LargeObject &operator=(LargeObject &&other) {
    for (int i = 0; i < 3; ++i)
      data[i] = other.data[i];
    return *this;
  }

  uint64_t data[3] = {1, 1, 1};
};
static_assert(sizeof(LargeObject) == 24);

// Non-trivial type owning another tracked type (`LargeObject`). Copying it also
// invokes `LargeObject`'s copy constructor, but CopyProf must emit only a
// single report for the outer 32-byte object.
struct NestedObject {
  NestedObject() {}
  ~NestedObject() {}
  NestedObject(const NestedObject &other) : inner(other.inner) {}

  LargeObject inner;
  uint64_t extra = 2;
};
static_assert(sizeof(NestedObject) == 32);

// Non-trivial type that writes to its own fields during destruction. Stores
// inside a destructor are ignored by CopyProf, so an otherwise unmodified copy
// must still be reported.
struct MutatingDtorObject {
  MutatingDtorObject() {}
  ~MutatingDtorObject() { data[0] = 0; }
  MutatingDtorObject(const MutatingDtorObject &other) {
    for (int i = 0; i < 3; ++i)
      data[i] = other.data[i];
  }

  uint64_t data[3] = {1, 1, 1};
};
static_assert(sizeof(MutatingDtorObject) == 24);

void ReportUnnecessaryCopy() {
  LargeObject w;
  LargeObject w2 = w;
  // CHECK: [copyprof] Destroyed unnecessary copy amounting to 24 bytes:
  // CHECK: ReportUnnecessaryCopy{{(\(\))?}} {{.*}}simple_test.cpp
}

void ReportUnnecessaryCopyAssignment() {
  LargeObject w;
  LargeObject w2;
  w2 = w;
  // CHECK: [copyprof] Destroyed unnecessary copy amounting to 24 bytes:
  // CHECK: ReportUnnecessaryCopyAssignment{{(\(\))?}} {{.*}}simple_test.cpp
}

void NoReportWhenModified() {
  LargeObject w;
  LargeObject w2 = w;

  w2.data[0] = 777;
}

void NoReportMemset() {
  LargeObject w;
  LargeObject w2 = w;

  // TODO: Hide the size so the compiler emits a libc call to the interceptor
  // rather than an uninstrumented inline lowering. Remove once memory
  // intrinsics are instrumented.
  int size = sizeof(w2.data);
  DoNotOptimize(&size);
  std::memset(w2.data, 0x66, size);
}

void NoReportMemcpy() {
  LargeObject w;
  LargeObject w2 = w;

  // TODO: Hide the size and source contents so the compiler emits a libc
  // `memcpy` call to the interceptor rather than lowering to `memset` or an
  // uninstrumented inline copy. Remove once memory intrinsics are instrumented.
  int size = sizeof(w2.data);
  uint64_t source[3] = {2, 3, 4};
  DoNotOptimize(&size);
  DoNotOptimize(source);
  std::memcpy(w2.data, source, size);
}

void NoReportMemmove() {
  LargeObject w;
  LargeObject w2 = w;

  // TODO: Use an overlapping range and hide the size so the compiler emits a
  // libc `memmove` call to the interceptor rather than downgrading to
  // `memcpy`/`memset` or an uninstrumented inline move. Remove once memory
  // intrinsics are instrumented.
  int size = 2 * sizeof(uint64_t);
  DoNotOptimize(&size);
  std::memmove(&w2.data[1], &w2.data[0], size);
}

void NoReportWhenMoved() {
  LargeObject w;
  LargeObject moved = std::move(w);
  LargeObject moved_assigned;
  moved_assigned = std::move(moved);
}

void ReportNestedCopyOnlyOnce() {
  NestedObject outer;
  NestedObject copy = outer;
  // CHECK: [copyprof] Destroyed unnecessary copy amounting to 32 bytes:
  // CHECK: ReportNestedCopyOnlyOnce{{(\(\))?}} {{.*}}simple_test.cpp
}

void ReportWhenMutatedInDtor() {
  MutatingDtorObject obj;
  MutatingDtorObject copy = obj;
  // CHECK: [copyprof] Destroyed unnecessary copy amounting to 24 bytes:
  // CHECK: ReportWhenMutatedInDtor{{(\(\))?}} {{.*}}simple_test.cpp
}

int main() {
  NoReportTooSmall();
  ReportUnnecessaryCopy();
  ReportUnnecessaryCopyAssignment();
  NoReportWhenModified();
  NoReportMemset();
  NoReportMemcpy();
  NoReportMemmove();
  NoReportWhenMoved();
  ReportNestedCopyOnlyOnce();
  ReportWhenMutatedInDtor();

  return 0;
}
