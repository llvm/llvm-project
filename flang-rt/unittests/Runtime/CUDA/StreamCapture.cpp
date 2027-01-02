//===-- unittests/Runtime/CUDA/StreamCapture.cpp ----------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "cuda_runtime.h"
#include "gtest/gtest.h"
#include "flang/Runtime/CUDA/allocatable.h"
#include "flang/Runtime/CUDA/descriptor.h"
#include "flang/Runtime/CUDA/graph.h"
#include "flang/Runtime/CUDA/stream.h"
#include <atomic>
#include <chrono>
#include <thread>

using namespace Fortran::runtime;
using namespace Fortran::runtime::cuda;

static int freedBlocks{0};
static void NoteFree(void *) { ++freedBlocks; }

namespace {
struct StreamCaptureTest : public ::testing::Test {
  void SetUp() override {
    CreateContext();
    freedBlocks = 0;
  }

  // Creates the context of the current device: not allowed in a capture.
  static void CreateContext() {
    void *p{nullptr};
    ASSERT_EQ(cudaSuccess, cudaMalloc(&p, 8));
    ASSERT_EQ(cudaSuccess, cudaFree(p));
  }

  static cudaStream_t BeginCapture(unsigned streamFlags = cudaStreamDefault) {
    cudaStream_t stream{nullptr};
    EXPECT_EQ(cudaSuccess, cudaStreamCreateWithFlags(&stream, streamFlags));
    EXPECT_EQ(cudaSuccess,
        RTNAME(CUFStreamBeginCapture)(stream, cudaStreamCaptureModeGlobal));
    return stream;
  }

  static cudaGraph_t EndCapture(cudaStream_t stream) {
    cudaGraph_t graph{nullptr};
    EXPECT_EQ(cudaSuccess, RTNAME(CUFStreamEndCapture)(stream, &graph));
    EXPECT_NE(graph, nullptr);
    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
    return graph;
  }
};
} // namespace

// What a routine with a local device pointer does on the host: allocate the
// descriptor at entry, then check the device, wait for the kernels and free
// the descriptor at exit. None of it may invalidate a stream capture.
static void DescriptorLifetimeInCapture(unsigned streamFlags) {
  cudaStream_t stream{StreamCaptureTest::BeginCapture(streamFlags)};
  Descriptor *desc{RTNAME(CUFAllocDescriptor)(64, __FILE__, __LINE__)};
  EXPECT_NE(desc, nullptr);
  EXPECT_TRUE(RTNAME(CUFDeviceIsActive)());
  RTNAME(CUFCleanupSynchronize)();
  RTNAME(CUFFreeDescriptor)(desc, __FILE__, __LINE__);
  cudaGraph_t graph{StreamCaptureTest::EndCapture(stream)};
  EXPECT_EQ(cudaSuccess, RTNAME(CUFGraphDestroy)(graph));
  EXPECT_EQ(cudaSuccess, cudaGetLastError());
}

TEST_F(StreamCaptureTest, DescriptorLifetimeOnBlockingStream) {
  DescriptorLifetimeInCapture(cudaStreamDefault);
}

TEST_F(StreamCaptureTest, DescriptorLifetimeOnNonBlockingStream) {
  DescriptorLifetimeInCapture(cudaStreamNonBlocking);
}

TEST_F(StreamCaptureTest, FreeAtOnceOutsideCapture) {
  int block{0};
  EXPECT_FALSE(CUFFreeOrKeepForCapturedGraphs(&block, &NoteFree));
  EXPECT_EQ(freedBlocks, 1);
}

// An executable graph can be launched after its graph is destroyed, so the
// block lives until both are destroyed.
TEST_F(StreamCaptureTest, FreeWhenGraphAndExecutableGraphAreDestroyed) {
  int block{0};
  cudaStream_t stream{BeginCapture()};
  EXPECT_TRUE(CUFFreeOrKeepForCapturedGraphs(&block, &NoteFree));
  cudaGraph_t graph{EndCapture(stream)};
  EXPECT_EQ(freedBlocks, 0);
  cudaGraphExec_t exec{nullptr};
  EXPECT_EQ(cudaSuccess, RTNAME(CUFGraphInstantiate)(&exec, graph, 0));
  EXPECT_EQ(cudaSuccess, RTNAME(CUFGraphDestroy)(graph));
  EXPECT_EQ(freedBlocks, 0);
  EXPECT_EQ(cudaSuccess, RTNAME(CUFGraphExecDestroy)(exec));
  EXPECT_EQ(freedBlocks, 1);
}

TEST_F(StreamCaptureTest, FreeWhenExecutableGraphIsDestroyedFirst) {
  int block{0};
  cudaStream_t stream{BeginCapture()};
  EXPECT_TRUE(CUFFreeOrKeepForCapturedGraphs(&block, &NoteFree));
  cudaGraph_t graph{EndCapture(stream)};
  cudaGraphExec_t exec{nullptr};
  EXPECT_EQ(cudaSuccess, RTNAME(CUFGraphInstantiate)(&exec, graph, 0));
  EXPECT_EQ(cudaSuccess, RTNAME(CUFGraphExecDestroy)(exec));
  EXPECT_EQ(freedBlocks, 0);
  EXPECT_EQ(cudaSuccess, RTNAME(CUFGraphDestroy)(graph));
  EXPECT_EQ(freedBlocks, 1);
}

// A capture that produced no graph does not keep the block.
TEST_F(StreamCaptureTest, FreeAfterFailedCapture) {
  int block{0};
  cudaStream_t stream{BeginCapture()};
  EXPECT_TRUE(CUFFreeOrKeepForCapturedGraphs(&block, &NoteFree));
  // Waiting for the device is not allowed and invalidates the capture.
  EXPECT_NE(cudaSuccess, cudaDeviceSynchronize());
  cudaGraph_t graph{nullptr};
  EXPECT_NE(cudaSuccess, RTNAME(CUFStreamEndCapture)(stream, &graph));
  EXPECT_EQ(freedBlocks, 1);
  (void)cudaGetLastError();
  EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

// The launch that uses the block may be in either capture.
TEST_F(StreamCaptureTest, BlockHeldByTwoCaptures) {
  int block{0};
  cudaStream_t stream1{BeginCapture()};
  cudaStream_t stream2{BeginCapture()};
  EXPECT_TRUE(CUFFreeOrKeepForCapturedGraphs(&block, &NoteFree));
  cudaGraph_t graph1{EndCapture(stream1)};
  cudaGraph_t graph2{EndCapture(stream2)};
  EXPECT_EQ(cudaSuccess, RTNAME(CUFGraphDestroy)(graph1));
  EXPECT_EQ(freedBlocks, 0);
  EXPECT_EQ(cudaSuccess, RTNAME(CUFGraphDestroy)(graph2));
  EXPECT_EQ(freedBlocks, 1);
}

// Freeing waits for the device, which is not allowed during another capture:
// the block is freed when that capture ends.
TEST_F(StreamCaptureTest, FreePostponedDuringAnotherCapture) {
  int block{0};
  cudaStream_t stream1{BeginCapture()};
  EXPECT_TRUE(CUFFreeOrKeepForCapturedGraphs(&block, &NoteFree));
  cudaGraph_t graph1{EndCapture(stream1)};
  cudaStream_t stream2{BeginCapture()};
  EXPECT_EQ(cudaSuccess, RTNAME(CUFGraphDestroy)(graph1));
  EXPECT_EQ(freedBlocks, 0);
  cudaGraph_t graph2{EndCapture(stream2)};
  EXPECT_EQ(freedBlocks, 1);
  EXPECT_EQ(cudaSuccess, RTNAME(CUFGraphDestroy)(graph2));
  EXPECT_EQ(cudaSuccess, cudaGetLastError());
}

// A capture ended without the wrapper is forgotten: blocks are freed at once
// again. The graph of that capture is not known, so its block is kept.
TEST_F(StreamCaptureTest, CaptureEndedWithoutWrapper) {
  int block1{0}, block2{0};
  cudaStream_t stream{BeginCapture()};
  EXPECT_TRUE(CUFFreeOrKeepForCapturedGraphs(&block1, &NoteFree));
  cudaGraph_t graph{nullptr};
  EXPECT_EQ(cudaSuccess, cudaStreamEndCapture(stream, &graph));
  RTNAME(CUFCleanupSynchronize)();
  EXPECT_FALSE(CUFFreeOrKeepForCapturedGraphs(&block2, &NoteFree));
  EXPECT_EQ(freedBlocks, 1);
  EXPECT_EQ(cudaSuccess, cudaGraphDestroy(graph));
  EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
  EXPECT_EQ(freedBlocks, 1);
  EXPECT_EQ(cudaSuccess, cudaGetLastError());
}

// Freeing nothing during a capture makes no CUDA call.
TEST_F(StreamCaptureTest, NullFreeDuringCapture) {
  cudaStream_t stream{BeginCapture()};
  RTNAME(CUFCleanupSynchronize)();
  EXPECT_TRUE(CUFFreeOrKeepForCapturedGraphs(nullptr, &NoteFree));
  RTNAME(CUFFreeDescriptor)(nullptr, __FILE__, __LINE__);
  cudaGraph_t graph{EndCapture(stream)};
  EXPECT_EQ(cudaSuccess, RTNAME(CUFGraphDestroy)(graph));
  EXPECT_EQ(freedBlocks, 0);
  EXPECT_EQ(cudaSuccess, cudaGetLastError());
}

// A capture ends without a graph when its stream is destroyed: nothing
// launches the captured kernels, so the block is freed.
TEST_F(StreamCaptureTest, StreamDestroyedDuringCapture) {
  int block{0};
  cudaStream_t stream{BeginCapture()};
  EXPECT_TRUE(CUFFreeOrKeepForCapturedGraphs(&block, &NoteFree));
  EXPECT_EQ(cudaSuccess, RTNAME(CUFStreamDestroy)(stream));
  EXPECT_EQ(freedBlocks, 1);
  RTNAME(CUFCleanupSynchronize)();
  EXPECT_FALSE(CUFFreeOrKeepForCapturedGraphs(&block, &NoteFree));
  EXPECT_EQ(freedBlocks, 2);
  EXPECT_EQ(cudaSuccess, cudaGetLastError());
}

// A capture on one device does not keep a thread from waiting for another
// device, and keeps the descriptors freed there.
TEST_F(StreamCaptureTest, CaptureOnAnotherDevice) {
  int devices{0};
  EXPECT_EQ(cudaSuccess, cudaGetDeviceCount(&devices));
  if (devices < 2) {
    GTEST_SKIP() << "needs two devices";
  }
  int block{0};
  EXPECT_EQ(cudaSuccess, cudaSetDevice(1));
  CreateContext();
  EXPECT_EQ(cudaSuccess, cudaSetDevice(0));
  cudaStream_t stream{BeginCapture()};
  EXPECT_EQ(cudaSuccess, cudaSetDevice(1));
  Descriptor *desc{RTNAME(CUFAllocDescriptor)(64, __FILE__, __LINE__)};
  EXPECT_TRUE(RTNAME(CUFDeviceIsActive)());
  RTNAME(CUFCleanupSynchronize)();
  RTNAME(CUFFreeDescriptor)(desc, __FILE__, __LINE__);
  EXPECT_TRUE(CUFFreeOrKeepForCapturedGraphs(&block, &NoteFree));
  EXPECT_EQ(cudaSuccess, cudaSetDevice(0));
  cudaGraph_t graph{EndCapture(stream)};
  EXPECT_EQ(freedBlocks, 0);
  EXPECT_EQ(cudaSuccess, RTNAME(CUFGraphDestroy)(graph));
  EXPECT_EQ(freedBlocks, 1);
  EXPECT_EQ(cudaSuccess, cudaGetLastError());
}

// Keeps \p block for a capture on device 0, then destroys the graph while
// device 1 is the current device. Returns false if there is one device.
static bool KeepBlockAndDestroyGraphOnAnotherDevice(int *block) {
  int devices{0};
  EXPECT_EQ(cudaSuccess, cudaGetDeviceCount(&devices));
  if (devices < 2) {
    return false;
  }
  EXPECT_EQ(cudaSuccess, cudaSetDevice(1));
  StreamCaptureTest::CreateContext();
  EXPECT_EQ(cudaSuccess, cudaSetDevice(0));
  cudaStream_t stream{StreamCaptureTest::BeginCapture()};
  EXPECT_TRUE(CUFFreeOrKeepForCapturedGraphs(block, &NoteFree));
  cudaGraph_t graph{StreamCaptureTest::EndCapture(stream)};
  EXPECT_EQ(cudaSuccess, cudaSetDevice(1));
  EXPECT_EQ(cudaSuccess, RTNAME(CUFGraphDestroy)(graph));
  // Device 0 may still run a launch of the graph.
  RTNAME(CUFCleanupSynchronize)();
  EXPECT_EQ(freedBlocks, 0);
  EXPECT_EQ(cudaSuccess, cudaSetDevice(0));
  return true;
}

// A block whose graph was destroyed while another device was the current one
// is freed when a routine next waits for its device.
TEST_F(StreamCaptureTest, FreeAtCleanupSynchronizeOnDeviceOfGraph) {
  int block{0};
  if (!KeepBlockAndDestroyGraphOnAnotherDevice(&block)) {
    GTEST_SKIP() << "needs two devices";
  }
  RTNAME(CUFCleanupSynchronize)();
  EXPECT_EQ(freedBlocks, 1);
  EXPECT_EQ(cudaSuccess, cudaGetLastError());
}

// The same when a routine next frees a descriptor on that device.
TEST_F(StreamCaptureTest, FreeAtNextFreeOnDeviceOfGraph) {
  int block{0}, other{0};
  if (!KeepBlockAndDestroyGraphOnAnotherDevice(&block)) {
    GTEST_SKIP() << "needs two devices";
  }
  EXPECT_FALSE(CUFFreeOrKeepForCapturedGraphs(&other, &NoteFree));
  EXPECT_EQ(freedBlocks, 2);
  EXPECT_EQ(cudaSuccess, cudaGetLastError());
}

// A capture may begin at any time while another thread enters and leaves
// routines that have a local device pointer.
TEST_F(StreamCaptureTest, CaptureBeginsDuringRoutineEntryAndExit) {
  std::atomic<bool> done{false};
  std::atomic<int> routineCalls{0};
  std::thread routines([&] {
    while (!done.load()) {
      Descriptor *desc{RTNAME(CUFAllocDescriptor)(64, __FILE__, __LINE__)};
      if (RTNAME(CUFDeviceIsActive)()) {
        RTNAME(CUFCleanupSynchronize)();
      }
      RTNAME(CUFFreeDescriptor)(desc, __FILE__, __LINE__);
      ++routineCalls;
      // The body of the routine. Without it this thread retakes the lock of
      // the runtime each time and the other thread gets no turn.
      std::this_thread::sleep_for(std::chrono::microseconds(10));
    }
  });
  cudaStream_t stream{nullptr};
  EXPECT_EQ(cudaSuccess, cudaStreamCreate(&stream));
  int invalidated{0};
  for (int i{0}; i < 1000 || routineCalls.load() < 200; ++i) {
    cudaGraph_t graph{nullptr};
    if (RTNAME(CUFStreamBeginCapture)(stream, cudaStreamCaptureModeGlobal) !=
            cudaSuccess ||
        RTNAME(CUFStreamEndCapture)(stream, &graph) != cudaSuccess ||
        RTNAME(CUFGraphDestroy)(graph) != cudaSuccess) {
      ++invalidated;
    }
    std::this_thread::yield();
  }
  done = true;
  routines.join();
  EXPECT_EQ(invalidated, 0);
  EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
  EXPECT_EQ(cudaSuccess, cudaGetLastError());
}

// A capture the runtime was not told about is left alone: it fails as before.
TEST_F(StreamCaptureTest, NoRelaxedModeInUntrackedCapture) {
  cudaStream_t stream{nullptr};
  EXPECT_EQ(cudaSuccess, cudaStreamCreate(&stream));
  EXPECT_EQ(
      cudaSuccess, cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  {
    RelaxedStreamCaptureScope relaxedCapture;
    EXPECT_NE(cudaSuccess, cudaFree(nullptr));
  }
  cudaGraph_t graph{nullptr};
  EXPECT_NE(cudaSuccess, cudaStreamEndCapture(stream, &graph));
  EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
  (void)cudaGetLastError();
}
