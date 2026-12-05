//===- LocationChecking.cpp - Report passes that drop locations -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// An instrumentation that reports passes that create IR without a location,
// like LLVM's -debugify-each.
//
//===----------------------------------------------------------------------===//

#include "PassDetail.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/Pass/PassInstrumentation.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/JSON.h"

using namespace mlir;

/// Returns true if `loc` carries no information; a NameLoc carries its name.
static bool hasNoInformation(Location loc) {
  if (isa<UnknownLoc>(loc))
    return true;
  if (auto callSite = dyn_cast<CallSiteLoc>(loc))
    return hasNoInformation(callSite.getCallee()) &&
           hasNoInformation(callSite.getCaller());
  if (auto fused = dyn_cast<FusedLoc>(loc))
    return llvm::all_of(fused.getLocations(), hasNoInformation);
  return false;
}

/// Calls `onOp` for every operation and `onArg` for every block argument under
/// `root` (including `root`) without a location, in walk order.
static void forEachUnknown(Operation *root, bool includeConstants,
                           function_ref<void(Operation *)> onOp,
                           function_ref<void(BlockArgument)> onArg) {
  root->walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (hasNoInformation(op->getLoc()) &&
        (includeConstants || !op->hasTrait<OpTrait::ConstantLike>()))
      onOp(op);
    for (Region &region : op->getRegions())
      for (Block &block : region)
        for (BlockArgument arg : block.getArguments())
          if (hasNoInformation(arg.getLoc()))
            onArg(arg);
  });
}

/// Returns the nearest location with information at or above `op`, or
/// `fallback`.
static Location nearestKnownLocation(Operation *op, Location fallback) {
  for (; op; op = op->getParentOp())
    if (!hasNoInformation(op->getLoc()))
      return op->getLoc();
  return fallback;
}

/// Returns the file name of the top-level op's location.
static std::string getInputFileName(Operation *op) {
  while (Operation *parent = op->getParentOp())
    op = parent;
  std::string name;
  op->getLoc()->walk([&](Location loc) {
    if (auto fileLoc = dyn_cast<FileLineColRange>(loc)) {
      name = fileLoc.getFilename().str();
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return name;
}

namespace {
/// Ops are identified by address: a new op at the address of an erased one is
/// missed, never falsely reported.
struct UnknownSet {
  llvm::DenseSet<Operation *> ops;
  llvm::DenseSet<void *> blockArgs;
};

class LocationCheckInstrumentation : public PassInstrumentation {
public:
  LocationCheckInstrumentation(bool emitRemarks, bool includeConstants,
                               std::unique_ptr<raw_ostream> jsonOutput)
      : emitRemarks(emitRemarks), includeConstants(includeConstants),
        jsonOutput(std::move(jsonOutput)) {}

private:
  void runBeforePass(Pass *pass, Operation *op) override;
  void runAfterPass(Pass *pass, Operation *op) override;
  void runAfterPassFailed(Pass *pass, Operation *op) override;

  UnknownSet collect(Operation *root) const;
  void checkInput(Operation *op);
  void report(StringRef phase, StringRef passArg, Operation *anchor,
              unsigned numOps, unsigned numArgs, unsigned numBefore,
              Operation *firstOp, Operation *firstArgOwner);

  bool emitRemarks;
  bool includeConstants;
  std::unique_ptr<raw_ostream> jsonOutput;
  /// The objects without a location before each running pass.
  llvm::DenseMap<std::pair<Pass *, Operation *>, UnknownSet> before;
  bool inputChecked = false;
};
} // namespace

UnknownSet LocationCheckInstrumentation::collect(Operation *root) const {
  UnknownSet set;
  forEachUnknown(
      root, includeConstants, [&](Operation *op) { set.ops.insert(op); },
      [&](BlockArgument arg) {
        set.blockArgs.insert(arg.getAsOpaquePointer());
      });
  return set;
}

void LocationCheckInstrumentation::checkInput(Operation *op) {
  if (inputChecked)
    return;
  inputChecked = true;
  Operation *top = op;
  while (Operation *parent = top->getParentOp())
    top = parent;
  unsigned numOps = 0, numArgs = 0;
  Operation *firstOp = nullptr, *firstArgOwner = nullptr;
  forEachUnknown(
      top, includeConstants,
      [&](Operation *o) {
        if (!numOps++)
          firstOp = o;
      },
      [&](BlockArgument arg) {
        if (!numArgs++)
          firstArgOwner = arg.getOwner()->getParentOp();
      });
  if (numOps || numArgs)
    report("input", "", top, numOps, numArgs, /*numBefore=*/0, firstOp,
           firstArgOwner);
}

void LocationCheckInstrumentation::runBeforePass(Pass *pass, Operation *op) {
  checkInput(op);
  if (isa<detail::OpToOpPassAdaptor>(pass))
    return;
  before[{pass, op}] = collect(op);
}

void LocationCheckInstrumentation::runAfterPassFailed(Pass *pass,
                                                      Operation *op) {
  before.erase({pass, op});
}

void LocationCheckInstrumentation::runAfterPass(Pass *pass, Operation *op) {
  auto it = before.find({pass, op});
  if (it == before.end())
    return;
  UnknownSet old = std::move(it->second);
  before.erase(it);
  unsigned numOps = 0, numArgs = 0;
  Operation *firstOp = nullptr, *firstArgOwner = nullptr;
  forEachUnknown(
      op, includeConstants,
      [&](Operation *o) {
        if (old.ops.contains(o))
          return;
        if (!numOps++)
          firstOp = o;
      },
      [&](BlockArgument arg) {
        if (old.blockArgs.contains(arg.getAsOpaquePointer()))
          return;
        if (!numArgs++)
          firstArgOwner = arg.getOwner()->getParentOp();
      });
  if (!numOps && !numArgs)
    return;
  StringRef passArg = pass->getArgument();
  report("pass", passArg.empty() ? pass->getName() : passArg, op, numOps,
         numArgs, old.ops.size() + old.blockArgs.size(), firstOp,
         firstArgOwner);
}

void LocationCheckInstrumentation::report(StringRef phase, StringRef passArg,
                                          Operation *anchor, unsigned numOps,
                                          unsigned numArgs, unsigned numBefore,
                                          Operation *firstOp,
                                          Operation *firstArgOwner) {
  // Describe the first offender by its name and the op that contains it.
  Operation *where = firstOp ? firstOp->getParentOp() : firstArgOwner;
  std::string first =
      firstOp ? ("'" + firstOp->getName().getStringRef() + "'").str()
              : std::string("a block argument");
  if (where)
    first += (" in '" + where->getName().getStringRef() + "'").str();
  Location loc = nearestKnownLocation(where ? where : anchor, anchor->getLoc());

  if (emitRemarks) {
    InFlightDiagnostic diag = emitRemark(loc);
    diag << "location check: ";
    if (phase == "input")
      diag << "the input has ";
    else
      diag << "pass '" << passArg << "' introduced ";
    diag << numOps << " operation(s) and " << numArgs
         << " block argument(s) with unknown location; first: " << first;
  }

  if (!jsonOutput)
    return;
  std::string locStr;
  llvm::raw_string_ostream locOs(locStr);
  loc.print(locOs);
  llvm::json::OStream json(*jsonOutput);
  json.object([&] {
    json.attribute("phase", phase);
    json.attribute("pass", passArg);
    json.attribute("anchor", anchor->getName().getStringRef());
    json.attribute("ops", numOps);
    json.attribute("block_args", numArgs);
    json.attribute("unknown_before", numBefore);
    json.attribute("first_op",
                   firstOp ? firstOp->getName().getStringRef() : StringRef());
    json.attribute("first_parent",
                   where ? where->getName().getStringRef() : StringRef());
    json.attribute("loc", locStr);
    json.attribute("input", getInputFileName(anchor));
  });
  *jsonOutput << "\n";
  jsonOutput->flush();
}

void PassManager::enableLocationChecking(
    bool emitRemarks, bool includeConstants,
    std::unique_ptr<raw_ostream> jsonOutput) {
  addInstrumentation(std::make_unique<LocationCheckInstrumentation>(
      emitRemarks, includeConstants, std::move(jsonOutput)));
}
