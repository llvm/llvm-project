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
// - the entry operation is replaced by an acc.map_info of the value loaded from
//   the pointer variable, so the map is of the pointee and its result is the
//   device address of the data.
// - in the region of the construct that lists the entry, the loads of the
//   pointer variable are replaced by the result of the map, the device address
//   of the data. When the region does more than read the pointer variable, it
//   is replaced by a device-side slot that holds that device address.
//
//   %p = load %slot
//   %e = acc.map_info %p : !ptr<f32> bounds(%b) ... -> !ptr<f32>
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

/// The region of a construct that lists a data operand, if it has one.
Region *getConstructRegion(Operation *user) {
  if (isa<acc::ParallelOp, acc::KernelsOp, acc::SerialOp, acc::DataOp>(user))
    return &user->getRegion(0);
  return nullptr;
}

/// Replace \p entry with an acc.map_info of \p pointee, the data that the
/// pointer variable points to. The exit effects are folded into the map flags,
/// so the paired exit operations are dropped, and the location of the first one
/// becomes the location of the exit effects.
acc::MapInfoOp replaceWithMapInfo(Operation *entry, Value pointee,
                                  OpBuilder &builder) {
  Location loc = entry->getLoc();
  Value entryResult = acc::getAccVar(entry);
  Type pointeeType = cast<cir::PointerType>(pointee.getType()).getPointee();
  acc::MapFlags flags =
      acc::computeDataClauseMapFlags(entry, /*ptrAndObj=*/false);

  auto mapInfo = acc::MapInfoOp::create(
      builder, loc, pointee.getType(), pointee, pointeeType, flags,
      /*varPtrPtr=*/Value(), /*desc=*/Value(), acc::DataDescKind::none,
      acc::getBounds(entry), acc::getVarName(entry));

  SmallVector<Operation *> exitOps = acc::getPairedDataExitOps(entryResult);
  // Set the location of the exit if different from the entry.
  if (!exitOps.empty() && exitOps.front()->getLoc() != loc)
    mapInfo.setExitLoc(exitOps.front()->getLoc());
  for (Operation *exitOp : exitOps)
    exitOp->erase();

  entryResult.replaceAllUsesWith(mapInfo.getAccVar());
  entry->erase();
  return mapInfo;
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

  acc::MapInfoOp mapInfo = replaceWithMapInfo(entry, pointee, builder);

  // Use the device address of the pointee in the regions of the construct.
  SmallVector<Operation *> users(mapInfo.getAccVar().getUsers());
  for (Operation *user : users) {
    Region *region = getConstructRegion(user);
    if (region && !region->empty())
      useDeviceAddress(hostSlot, mapInfo.getAccVar(), *region,
                       name.value_or(""));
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
      if (isPointerSection(op))
        sections.push_back(op);
    });
    for (Operation *op : sections)
      rewritePointerSection(op);
  }
};

} // namespace
