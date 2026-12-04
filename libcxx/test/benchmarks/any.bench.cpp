//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: c++03, c++11, c++14

#include <any>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "benchmark/benchmark.h"
#include "test_macros.h"

namespace {

// Too large to fit in std::any's small buffer (which can hold 3 pointers), so it is heap-allocated.
struct Large {
  void* data[4];
};

template <class Factory>
void any_benchmarks(std::string payload, Factory make) {
  auto bench = [&](std::string operation, auto f) {
    benchmark::RegisterBenchmark("std::any::" + operation + " (" + payload + ")", f);
  };

  bench("ctor(const Self&)", [make](auto& st) TEST_ALIGN_BENCHMARK {
    std::any src(make());
    for (auto _ : st) {
      benchmark::DoNotOptimize(src);
      std::any dst(src);
      benchmark::DoNotOptimize(dst);
    }
  });

  // Move-construct back and forth between two objects. The moved-from object is empty, so
  // destroying it before constructing into it again is cheap.
  bench("ctor(Self&&)", [make](auto& st) TEST_ALIGN_BENCHMARK {
    std::any storage[2] = {std::any(make()), std::any()};
    std::any* src       = &storage[0];
    std::any* dst       = &storage[1];
    for (auto _ : st) {
      benchmark::DoNotOptimize(*src);
      dst->~any();
      ::new (static_cast<void*>(dst)) std::any(std::move(*src));
      benchmark::DoNotOptimize(*dst);
      std::swap(src, dst);
    }
  });

  // Move-assign back and forth between two objects. The destination is always empty.
  bench("operator=(Self&&)", [make](auto& st) TEST_ALIGN_BENCHMARK {
    std::any storage[2] = {std::any(make()), std::any()};
    std::any* src       = &storage[0];
    std::any* dst       = &storage[1];
    for (auto _ : st) {
      benchmark::DoNotOptimize(*src);
      benchmark::DoNotOptimize(*dst);
      *dst = std::move(*src);
      benchmark::DoNotOptimize(*dst);
      std::swap(src, dst);
    }
  });

  bench("swap(Self&)", [make](auto& st) TEST_ALIGN_BENCHMARK {
    std::any a(make());
    std::any b(make());
    for (auto _ : st) {
      benchmark::DoNotOptimize(a);
      benchmark::DoNotOptimize(b);
      a.swap(b);
      benchmark::DoNotOptimize(a);
      benchmark::DoNotOptimize(b);
    }
  });
}

} // namespace

int main(int argc, char** argv) {
  any_benchmarks("int", [] { return 42; });
  any_benchmarks("short string", [] { return std::string("hello"); });
  any_benchmarks("long string", [] { return std::string(100, 'x'); });
  any_benchmarks("shared_ptr<int>", [] { return std::make_shared<int>(42); });
  any_benchmarks("vector<int>", [] { return std::vector<int>(16, 42); });
  any_benchmarks("heap allocated", [] { return Large{}; });

  benchmark::Initialize(&argc, argv);
  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
  return 0;
}
