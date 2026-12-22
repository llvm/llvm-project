//===- ACCCIRPointerSectionRewrite.cpp - Map pointees of pointer sections -===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Rewrites pointer sections to map the pointees instead of the pointer
// variables. A data clause with a section of a pointer variable, such as
// copyin(p[0:4]), reaches this pass as a data entry operation on the address of
// the pointer variable, with the bounds of the section:
//
//   %e = acc.copyin varPtr(%slot : !cir.ptr<!cir.ptr<f32>>) bounds(%b)
//
// The bounds describe the data the pointer points to, not the pointer
// variable. This pass maps that data:
//
// - the entry operation, and the exit operation paired with it, map the value
//   loaded from the pointer variable instead of the variable, so the map is of
//   the pointee and the result of the entry operation is the device address of
//   the data.
// - in the region of the construct that lists the entry, the loads of the
//   pointer variable are replaced by that device address. When the region does
//   more than read the pointer variable, it is replaced by a device-side slot
//   that holds that device address.
//
//   %p = load %slot
//   %e = acc.copyin varPtr(%p : !ptr<f32>) bounds(%b) ... -> !ptr<f32>
//   acc.parallel dataOperands(%e) {
//     ... uses of %e in place of loads of %slot ...
//   }
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/Passes.h"

#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/Dialect/OpenACC/OpenACCUtils.h"
#include "mlir/Dialect/OpenACC/OpenACCUtilsCG.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Transforms/RegionUtils.h"

#include <optional>

#define GEN_PASS_DEF_ACCCIRPOINTERSECTIONREWRITE
#include "clang/CIR/Dialect/Passes.h.inc"

using namespace mlir;

namespace {

/// Whether \p op is a data entry operation on a section of a pointer variable:
/// it has bounds, and its variable is the address of a pointer.
bool isPointerSection(Operation *op) {
  if (!isa<acc::CopyinOp, acc::CreateOp, acc::PresentOp, acc::NoCreateOp,
           acc::UpdateDeviceOp, acc::GetDevicePtrOp>(op))
    return false;
  if (acc::getBounds(op).empty() || acc::getVarPtrPtr(op))
    return false;
  Value var = acc::getVar(op);
  if (!var || !isa<cir::PointerType>(var.getType()))
    return false;
  Type varType = acc::getVarType(op);
  return varType && isa<cir::PointerType>(varType);
}

/// Whether \p op is a data operation on a pointer variable without a section,
/// such as copy(p). It maps the pointer variable itself, not the data that the
/// pointer points to, so it is left alone and the pass warns about it.
bool isPointerWithoutSection(Operation *op) {
  if (!isa<acc::CopyinOp, acc::CreateOp, acc::PresentOp, acc::NoCreateOp,
           acc::UpdateDeviceOp, acc::GetDevicePtrOp>(op) ||
      !acc::getBounds(op).empty() || acc::getVarPtrPtr(op))
    return false;
  Value var = acc::getVar(op);
  Type varType = acc::getVarType(op);
  return var && isa<cir::PointerType>(var.getType()) && varType &&
         isa<cir::PointerType>(varType);
}

/// The region of a compute construct that lists a data operand, if it is one.
/// The code in the region of a data construct runs on the host, so it keeps
/// using the pointer variable.
Region *getComputeRegion(Operation *user) {
  if (isa<ACC_COMPUTE_CONSTRUCT_OPS>(user))
    return &user->getRegion(0);
  return nullptr;
}

/// Make \p entry, and the exit operations paired with it, operate on \p
/// pointee, the data that the pointer variable points to, instead of on the
/// variable. Return the result of \p entry, which is now the device address of
/// the data.
Value retargetToPointee(Operation *entry, Value pointee) {
  Value hostSlot = acc::getVar(entry);
  Type pointeeType = cast<cir::PointerType>(pointee.getType()).getPointee();
  Value entryResult = acc::getAccVar(entry);

  SmallVector<Operation *> ops = acc::getPairedDataExitOps(entryResult);
  ops.push_back(entry);
  for (Operation *op : ops) {
    op->replaceUsesOfWith(hostSlot, pointee);
    if (op->hasAttr("varType"))
      op->setAttr("varType", TypeAttr::get(pointeeType));
  }
  entryResult.setType(pointee.getType());
  return entryResult;
}

/// Returns the plain loads of \p slot inside \p region, or std::nullopt if the
/// region uses the slot in any other way (store, address escape, volatile or
/// atomic access).
std::optional<SmallVector<cir::LoadOp>> getOnlyLoadsInRegion(Value slot,
                                                             Region &region) {
  SmallVector<cir::LoadOp> loads;
  for (Operation *user : slot.getUsers()) {
    if (!region.isAncestor(user->getParentRegion()))
      continue;
    auto load = dyn_cast<cir::LoadOp>(user);
    if (!load || load.isVolatileOrAtomic())
      return std::nullopt;
    loads.push_back(load);
  }
  return loads;
}

/// Make the code in \p region use the device address \p deviceAddr in place of
/// the host pointer variable \p hostSlot.
void useDeviceAddress(Value hostSlot, Value deviceAddr, Region &region,
                      StringRef name) {
  // When the region only reads the pointer variable, its loads yield the device
  // address directly.
  if (std::optional<SmallVector<cir::LoadOp>> loads =
          getOnlyLoadsInRegion(hostSlot, region)) {
    for (cir::LoadOp load : *loads) {
      load.getResult().replaceAllUsesWith(deviceAddr);
      load.erase();
    }
    return;
  }

  // Otherwise, for example when the region assigns to the pointer variable or
  // takes its address, the region needs storage: a device-side slot holding the
  // device address.
  auto slotType = cast<cir::PointerType>(hostSlot.getType());
  OpBuilder builder = OpBuilder::atBlockBegin(&region.front());
  DataLayout layout = DataLayout::closest(region.getParentOp());
  auto deviceSlot = cir::AllocaOp::create(
      builder, deviceAddr.getLoc(), slotType, name,
      builder.getI64IntegerAttr(
          layout.getTypeABIAlignment(slotType.getPointee())));
  if (!name.empty())
    deviceSlot->setDiscardableAttr(
        acc::getVarNameAttrName(),
        acc::VarNameAttr::get(builder.getContext(), name));
  cir::StoreOp::create(builder, deviceAddr.getLoc(), deviceAddr, deviceSlot);
  replaceAllUsesInRegionWith(hostSlot, deviceSlot.getResult(), region);
}

/// Rewrite the pointer section \p entry: it maps the pointee, and the regions
/// of the constructs that list it use the device address of the pointee.
void rewritePointerSection(Operation *entry) {
  Value hostSlot = acc::getVar(entry);
  std::optional<StringRef> name = acc::getVarName(entry);

  OpBuilder builder(entry);
  Value pointee = cir::LoadOp::create(builder, entry->getLoc(), hostSlot);

  Value deviceAddr = retargetToPointee(entry, pointee);

  // Use the device address of the pointee in the regions of the constructs.
  SmallVector<Operation *> users(deviceAddr.getUsers());
  for (Operation *user : users) {
    Region *region = getComputeRegion(user);
    if (region && !region->empty())
      useDeviceAddress(hostSlot, deviceAddr, *region, name.value_or(""));
  }
}

class ACCCIRPointerSectionRewrite
    : public impl::ACCCIRPointerSectionRewriteBase<
          ACCCIRPointerSectionRewrite> {
public:
  using ACCCIRPointerSectionRewriteBase::ACCCIRPointerSectionRewriteBase;

  void runOnOperation() override {
    SmallVector<Operation *> sections;
    getOperation()->walk([&](Operation *op) {
      if (isPointerWithoutSection(op))
        op->emitWarning("data clause on a pointer without a section maps only "
                        "the pointer itself; use a section such as p[0:n] to "
                        "map the data it points to");
      else if (isPointerSection(op))
        sections.push_back(op);
    });
    for (Operation *op : sections)
      rewritePointerSection(op);
  }
};

} // namespace
