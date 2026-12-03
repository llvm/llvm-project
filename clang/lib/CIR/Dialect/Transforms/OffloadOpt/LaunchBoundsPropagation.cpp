//===- LaunchBoundsPropagation.cpp - Infer kernel launch bounds -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/Passes.h"
#include "clang/CIR/Dialect/Transforms/OffloadOpt/OffloadLaunch.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/NVVMAttributes.h"

namespace mlir {
#define GEN_PASS_DEF_OFFLOADLAUNCHBOUNDSPROPAGATION
#include "clang/CIR/Dialect/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace cir;

namespace {

// Threads per block for one launch, or nullopt when the block size is not a
// compile-time value or could not be traced.
static std::optional<uint64_t> constBlockSize(cir::OffloadLaunchOp launch) {
  cir::Dim3 block = cir::traceDim3(launch.getBlock());
  if (!block.isTraced())
    return std::nullopt;

  auto asInt = [](mlir::Value v) -> std::optional<uint64_t> {
    auto cst = v.getDefiningOp<cir::ConstantOp>();
    auto i = cst ? mlir::dyn_cast<cir::IntAttr>(cst.getValue()) : nullptr;
    if (!i)
      return std::nullopt;
    return i.getUInt();
  };
  std::optional<uint64_t> x = asInt(block.x);
  std::optional<uint64_t> y = asInt(block.y);
  std::optional<uint64_t> z = asInt(block.z);
  if (!x || !y || !z)
    return std::nullopt;

  // `getOverallMaxNTID` takes the product of the vector, so a flattened scalar
  // and a 3-vector mean the same thing to the backend.
  return *x * *y * *z;
}

// Largest block any launch uses. Null when one is not a constant: the bound is
// a hard contract.
static std::optional<uint64_t>
maxBlockSize(llvm::ArrayRef<cir::OffloadLaunchOp> launches) {
  uint64_t maxSize = 0;
  for (cir::OffloadLaunchOp launch : launches) {
    std::optional<uint64_t> size = constBlockSize(launch);
    if (!size)
      return std::nullopt;
    maxSize = std::max(maxSize, *size);
  }
  return maxSize ? std::optional<uint64_t>(maxSize) : std::nullopt;
}

// Stamp the target launch-bound attr. NVPTX only for now: HIP already carries
// `amdgpu-flat-work-group-size` on every kernel, so propagating there is an
// overwrite rather than an addition and needs its own provenance story.
// Tighten, never loosen: a user's __launch_bounds__ is a promise we may
// sharpen but must not widen. The NVPTX attr name has to match what CIRGen
// writes in Targets/NVPTX.cpp or the two mechanisms drift apart.
static bool setLaunchBound(cir::FuncOp kernel, uint64_t bound,
                           mlir::OpBuilder &builder) {
  switch (kernel.getCallingConv()) {
  case cir::CallingConv::PTXKernel: {
    std::string name = ("cir." + llvm::NVVMAttr::MaxNTID).str();
    if (auto existing = kernel->getAttrOfType<mlir::StringAttr>(name)) {
      uint64_t prev;
      if (!llvm::to_integer(existing.getValue(), prev, 10))
        return false;
      if (prev <= bound)
        return false;
    }
    kernel->setAttr(name, builder.getStringAttr(llvm::utostr(bound)));
    return true;
  }
  default:
    return false;
  }
}

struct OffloadLaunchBoundsPropagationPass
    : public impl::OffloadLaunchBoundsPropagationBase<
          OffloadLaunchBoundsPropagationPass> {
  void runOnOperation() override;
};

void OffloadLaunchBoundsPropagationPass::runOnOperation() {
  mlir::ModuleOp container = getOperation();
  if (!cir::isLinkedOffloadContainer(container))
    return;
  mlir::OpBuilder builder(&getContext());
  bool changed = false;

  for (const auto &entry : cir::collectLaunches(container)) {
    llvm::ArrayRef<cir::OffloadLaunchOp> launches = entry.second;
    llvm::SmallVector<cir::FuncOp> kernels =
        cir::getLaunchedKernels(launches.front());
    // An open kernel may be launched elsewhere with a larger block.
    if (kernels.empty() || !llvm::all_of(kernels, cir::isClosedKernel))
      continue;

    std::optional<uint64_t> bound = maxBlockSize(launches);
    if (!bound)
      continue;

    // The launch configuration is host-side, so one bound applies to every
    // arch's copy of the kernel even when __CUDA_ARCH__ made the bodies differ.
    for (cir::FuncOp kernel : kernels)
      if (!kernel.isDeclaration() && setLaunchBound(kernel, *bound, builder))
        changed = true;
  }

  if (!changed)
    markAllAnalysesPreserved();
}

} // namespace

std::unique_ptr<Pass> mlir::createOffloadLaunchBoundsPropagationPass() {
  return std::make_unique<OffloadLaunchBoundsPropagationPass>();
}
