// RUN: %clangxx_copyprof -O0 -pthread %s -o %t
// RUN: %env_copyprof_opts=must_allocate=1:obj_size_threshold=48 %run %t 2>&1 | FileCheck %s --implicit-check-not="[copyprof] Destroyed unnecessary copy"
// RUN: %clangxx_copyprof -O2 -pthread %s -o %t
// RUN: %env_copyprof_opts=must_allocate=1:obj_size_threshold=48 %run %t 2>&1 | FileCheck %s --implicit-check-not="[copyprof] Destroyed unnecessary copy"

#include <cstddef>
#include <cstring>
#include <memory>
#include <thread>

struct AllocatingObject {
  explicit AllocatingObject(size_t total_size)
      : len_(total_size - sizeof(AllocatingObject)), data_(new char[len_]) {
    std::memset(data_.get(), 0, len_);
  }

  AllocatingObject(const AllocatingObject &other)
      : len_(other.len_), data_(new char[len_]) {
    std::memcpy(data_.get(), other.data_.get(), len_);
  }

  size_t len_;
  std::unique_ptr<char[]> data_;
  size_t reserved_ = 0;
};
static_assert(sizeof(AllocatingObject) == 24);

void WorkerCopy() {
  AllocatingObject orig(64);
  AllocatingObject copy = orig;
  // CHECK: [copyprof] Destroyed unnecessary copy amounting to 64 bytes:
  // CHECK: WorkerCopy{{(\(\))?}} {{.*}}multithreaded_test.cpp
}

int main() {
  std::thread worker(WorkerCopy);
  worker.join();
  return 0;
}
