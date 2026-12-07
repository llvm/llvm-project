//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: c++03

#include <cstddef>

#include "benchmark/benchmark.h"
#include "test_macros.h"

template <std::size_t Depth>
struct Chain : Chain<Depth - 1> {};

template <>
struct Chain<0> {
  virtual ~Chain() noexcept = default;
};

template <std::size_t Index, std::size_t Depth>
struct Dag : Dag<Index, Depth - 1>, Dag<Index + 1, Depth - 1> {};

template <std::size_t Index>
struct Dag<Index, 0> {
  virtual ~Dag() noexcept = default;
};

template <std::size_t Depth>
struct VChain : virtual VChain<Depth - 1> {};

template <>
struct VChain<0> {
  virtual ~VChain() noexcept = default;
};

template <std::size_t Index, std::size_t Depth>
struct VDag : virtual VDag<Index, Depth - 1>, virtual VDag<Index + 1, Depth - 1> {};

template <std::size_t Index>
struct VDag<Index, 0> {
  virtual ~VDag() noexcept = default;
};

template <std::size_t Depth>
struct [[gnu::visibility("hidden")]] HiddenChain : HiddenChain<Depth - 1> {};

template <>
struct [[gnu::visibility("hidden")]] HiddenChain<0> {
  virtual ~HiddenChain() noexcept = default;
};

template <std::size_t Index, std::size_t Depth>
struct [[gnu::visibility("hidden")]] HiddenDag : HiddenDag<Index, Depth - 1>, HiddenDag<Index + 1, Depth - 1> {};

template <std::size_t Index>
struct [[gnu::visibility("hidden")]] HiddenDag<Index, 0> {
  virtual ~HiddenDag() noexcept = default;
};

template <std::size_t Depth>
struct [[gnu::visibility("hidden")]] HiddenVChain : virtual HiddenVChain<Depth - 1> {};

template <>
struct [[gnu::visibility("hidden")]] HiddenVChain<0> {
  virtual ~HiddenVChain() noexcept = default;
};

template <std::size_t Index, std::size_t Depth>
struct [[gnu::visibility("hidden")]] HiddenVDag
    : virtual HiddenVDag<Index, Depth - 1>,
      virtual HiddenVDag<Index + 1, Depth - 1> {};

template <std::size_t Index>
struct [[gnu::visibility("hidden")]] HiddenVDag<Index, 0> {
  virtual ~HiddenVDag() noexcept = default;
};

template <typename Dyn, typename From, typename To = Dyn>
static TEST_ALIGN_BENCHMARK void DynCast(benchmark::State& state) {
  Dyn obj;
  From* from_ptr = &obj;
  for (auto _ : state) {
    To* to_ptr = dynamic_cast<To*>(from_ptr);
    benchmark::DoNotOptimize(to_ptr);
  }
}

// Downcast along a chain from base to the most derived type
BENCHMARK(DynCast<Chain<1>, Chain<0>>)->Name("dynamic_cast (Chain, short)");
BENCHMARK(DynCast<Chain<9>, Chain<0>>)->Name("dynamic_cast (Chain, long)");

BENCHMARK(DynCast<HiddenChain<1>, HiddenChain<0>>)->Name("dynamic_cast (HiddenChain, short)");
BENCHMARK(DynCast<HiddenChain<9>, HiddenChain<0>>)->Name("dynamic_cast (HiddenChain, long)");

// Downcast along a chain from base to the middle of the chain
BENCHMARK(DynCast<Chain<2>, Chain<0>, Chain<1>>)->Name("dynamic_cast (Chain middle, short)");
BENCHMARK(DynCast<Chain<8>, Chain<0>, Chain<4>>)->Name("dynamic_cast (Chain middle, long)");

BENCHMARK(DynCast<HiddenChain<2>, HiddenChain<0>, HiddenChain<1>>)->Name("dynamic_cast (HiddenChain middle, short)");
BENCHMARK(DynCast<HiddenChain<8>, HiddenChain<0>, HiddenChain<4>>)->Name("dynamic_cast (HiddenChain middle, long)");

// Downcast along a chain that fails
BENCHMARK(DynCast<Chain<1>, Chain<0>, Chain<9>>)->Name("dynamic_cast (Chain fail, short)");
BENCHMARK(DynCast<Chain<8>, Chain<0>, Chain<9>>)->Name("dynamic_cast (Chain fail, long)");

BENCHMARK(DynCast<HiddenChain<1>, HiddenChain<0>, HiddenChain<9>>)->Name("dynamic_cast (HiddenChain fail, short)");
BENCHMARK(DynCast<HiddenChain<8>, HiddenChain<0>, HiddenChain<9>>)->Name("dynamic_cast (HiddenChain fail, long)");

// Downcast along a virtual inheritance chain from base to the most derived type
BENCHMARK(DynCast<VChain<1>, VChain<0>>)->Name("dynamic_cast (VChain, short)");
BENCHMARK(DynCast<VChain<5>, VChain<0>>)->Name("dynamic_cast (VChain, long)");

BENCHMARK(DynCast<HiddenVChain<1>, HiddenVChain<0>>)->Name("dynamic_cast (HiddenVChain, short)");
BENCHMARK(DynCast<HiddenVChain<5>, HiddenVChain<0>>)->Name("dynamic_cast (HiddenVChain, long)");

// Downcast along a virtual inheritance chain from base to the middle of the chain
BENCHMARK(DynCast<VChain<2>, VChain<0>, VChain<1>>)->Name("dynamic_cast (VChain middle, short)");
BENCHMARK(DynCast<VChain<8>, VChain<0>, VChain<4>>)->Name("dynamic_cast (VChain middle, long)");

BENCHMARK(DynCast<HiddenVChain<2>, HiddenVChain<0>, HiddenVChain<1>>)
    ->Name("dynamic_cast (HiddenVChain middle, short)");
BENCHMARK(DynCast<HiddenVChain<8>, HiddenVChain<0>, HiddenVChain<4>>)->Name("dynamic_cast (HiddenVChain middle, long)");

// Downcast along a virtual chain that fails
BENCHMARK(DynCast<VChain<1>, VChain<0>, VChain<8>>)->Name("dynamic_cast (VChain fail, short)");
BENCHMARK(DynCast<VChain<5>, VChain<0>, VChain<8>>)->Name("dynamic_cast (VChain fail, long)");

BENCHMARK(DynCast<HiddenVChain<1>, HiddenVChain<0>, HiddenVChain<8>>)->Name("dynamic_cast (HiddenVChain fail, short)");
BENCHMARK(DynCast<HiddenVChain<5>, HiddenVChain<0>, HiddenVChain<8>>)->Name("dynamic_cast (HiddenVChain fail, long)");

// Downcast along a DAG from base to the most derived type
BENCHMARK(DynCast<Dag<0, 5>, Dag<5, 0>>)->Name("dynamic_cast (DAG rightmost)");
BENCHMARK(DynCast<Dag<0, 5>, Dag<0, 0>>)->Name("dynamic_cast (DAG leftmost)");

BENCHMARK(DynCast<HiddenDag<0, 5>, HiddenDag<5, 0>>)->Name("dynamic_cast (HiddenDAG rightmost)");
BENCHMARK(DynCast<HiddenDag<0, 5>, HiddenDag<0, 0>>)->Name("dynamic_cast (HiddenDAG leftmost)");

// Downcast along a DAG from base to the middle of the DAG
BENCHMARK(DynCast<Dag<0, 4>, Dag<4, 0>, Dag<1, 3>>)->Name("dynamic_cast (DAG rightmost middle)");
BENCHMARK(DynCast<Dag<0, 4>, Dag<0, 0>, Dag<0, 3>>)->Name("dynamic_cast (DAG leftmost middle)");

BENCHMARK(DynCast<HiddenDag<0, 4>, HiddenDag<4, 0>, HiddenDag<1, 3>>)
    ->Name("dynamic_cast (HiddenDAG rightmost middle)");
BENCHMARK(DynCast<HiddenDag<0, 4>, HiddenDag<0, 0>, HiddenDag<0, 3>>)->Name("dynamic_cast (HiddenDAG leftmost middle)");

// Sidecast along a DAG
BENCHMARK(DynCast<Dag<0, 3>, Dag<3, 0>, Dag<0, 0>>)->Name("dynamic_cast (DAG sidecast, 3 levels)");
BENCHMARK(DynCast<Dag<0, 3>, Dag<2, 1>, Dag<0, 1>>)->Name("dynamic_cast (DAG sidecast, 2 levels)");
BENCHMARK(DynCast<Dag<0, 3>, Dag<1, 2>, Dag<0, 2>>)->Name("dynamic_cast (DAG sidecast, 1 level)");

BENCHMARK(DynCast<HiddenDag<0, 3>, HiddenDag<3, 0>, HiddenDag<0, 0>>)
    ->Name("dynamic_cast (HiddenDAG sidecast, 3 levels)");
BENCHMARK(DynCast<HiddenDag<0, 3>, HiddenDag<2, 1>, HiddenDag<0, 1>>)
    ->Name("dynamic_cast (HiddenDAG sidecast, 2 levels)");
BENCHMARK(DynCast<HiddenDag<0, 3>, HiddenDag<1, 2>, HiddenDag<0, 2>>)
    ->Name("dynamic_cast (HiddenDAG sidecast, 1 level)");

// Sidecast along a DAG that fails
BENCHMARK(DynCast<Dag<0, 3>, Dag<3, 0>, Dag<0, 4>>)->Name("dynamic_cast (DAG sidecast fail, 3 levels)");
BENCHMARK(DynCast<Dag<0, 3>, Dag<2, 1>, Dag<0, 4>>)->Name("dynamic_cast (DAG sidecast fail, 2 levels)");
BENCHMARK(DynCast<Dag<0, 3>, Dag<1, 2>, Dag<0, 4>>)->Name("dynamic_cast (DAG sidecast fail, 1 level)");

BENCHMARK(DynCast<HiddenDag<0, 3>, HiddenDag<3, 0>, HiddenDag<0, 4>>)
    ->Name("dynamic_cast (HiddenDAG sidecast fail, 3 levels)");
BENCHMARK(DynCast<HiddenDag<0, 3>, HiddenDag<2, 1>, HiddenDag<0, 4>>)
    ->Name("dynamic_cast (HiddenDAG sidecast fail, 2 levels)");
BENCHMARK(DynCast<HiddenDag<0, 3>, HiddenDag<1, 2>, HiddenDag<0, 4>>)
    ->Name("dynamic_cast (HiddenDAG sidecast fail, 1 level)");

// Downcast along a virtual inheritance DAG from base to the most derived type
BENCHMARK(DynCast<VDag<0, 5>, VDag<5, 0>>)->Name("dynamic_cast (VDAG rightmost)");
BENCHMARK(DynCast<VDag<0, 5>, VDag<0, 0>>)->Name("dynamic_cast (VDAG leftmost)");

BENCHMARK(DynCast<HiddenVDag<0, 5>, HiddenVDag<5, 0>>)->Name("dynamic_cast (HiddenVDAG rightmost)");
BENCHMARK(DynCast<HiddenVDag<0, 5>, HiddenVDag<0, 0>>)->Name("dynamic_cast (HiddenVDAG leftmost)");

// Downcast along a virtual inheritance DAG from base to the middle of the DAG
BENCHMARK(DynCast<VDag<0, 5>, VDag<5, 0>, VDag<2, 3>>)->Name("dynamic_cast (VDAG rightmost middle)");
BENCHMARK(DynCast<VDag<0, 5>, VDag<0, 0>, VDag<0, 3>>)->Name("dynamic_cast (VDAG leftmost middle)");

BENCHMARK(DynCast<HiddenVDag<0, 5>, HiddenVDag<5, 0>, HiddenVDag<2, 3>>)
    ->Name("dynamic_cast (HiddenVDAG rightmost middle)");
BENCHMARK(DynCast<HiddenVDag<0, 5>, HiddenVDag<0, 0>, HiddenVDag<0, 3>>)
    ->Name("dynamic_cast (HiddenVDAG leftmost middle)");

// Sidecast along a virtual inheritance DAG
BENCHMARK(DynCast<VDag<0, 3>, VDag<3, 0>, VDag<0, 0>>)->Name("dynamic_cast (VDAG sidecast, 3 levels)");
BENCHMARK(DynCast<VDag<0, 3>, VDag<2, 1>, VDag<0, 1>>)->Name("dynamic_cast (VDAG sidecast, 2 levels)");
BENCHMARK(DynCast<VDag<0, 3>, VDag<1, 2>, VDag<0, 2>>)->Name("dynamic_cast (VDAG sidecast, 1 level)");

BENCHMARK(DynCast<HiddenVDag<0, 3>, HiddenVDag<3, 0>, HiddenVDag<0, 0>>)
    ->Name("dynamic_cast (HiddenVDAG sidecast, 3 levels)");
BENCHMARK(DynCast<HiddenVDag<0, 3>, HiddenVDag<2, 1>, HiddenVDag<0, 1>>)
    ->Name("dynamic_cast (HiddenVDAG sidecast, 2 levels)");
BENCHMARK(DynCast<HiddenVDag<0, 3>, HiddenVDag<1, 2>, HiddenVDag<0, 2>>)
    ->Name("dynamic_cast (HiddenVDAG sidecast, 1 level)");

// Sidecast along a virtual inheritance DAG that fails
BENCHMARK(DynCast<VDag<0, 3>, VDag<3, 0>, VDag<0, 4>>)->Name("dynamic_cast (VDAG sidecast fail, 3 levels)");
BENCHMARK(DynCast<VDag<0, 3>, VDag<2, 1>, VDag<0, 4>>)->Name("dynamic_cast (VDAG sidecast fail, 2 levels)");
BENCHMARK(DynCast<VDag<0, 3>, VDag<1, 2>, VDag<0, 4>>)->Name("dynamic_cast (VDAG sidecast fail, 1 level)");

BENCHMARK(DynCast<HiddenVDag<0, 3>, HiddenVDag<3, 0>, HiddenVDag<0, 4>>)
    ->Name("dynamic_cast (HiddenVDAG sidecast fail, 3 levels)");
BENCHMARK(DynCast<HiddenVDag<0, 3>, HiddenVDag<2, 1>, HiddenVDag<0, 4>>)
    ->Name("dynamic_cast (HiddenVDAG sidecast fail, 2 levels)");
BENCHMARK(DynCast<HiddenVDag<0, 3>, HiddenVDag<1, 2>, HiddenVDag<0, 4>>)
    ->Name("dynamic_cast (HiddenVDAG sidecast fail, 1 level)");

BENCHMARK_MAIN();
