//===- OpenACCUtilsPrivatization.cpp - OpenACC Privatization Utilities ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements utility functions for OpenACC privatization.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/OpenACC/OpenACCUtilsPrivatization.h"

#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;

bool acc::collectPassThroughResults(Operation *user, Value operand,
                                    SmallVectorImpl<Value> &results) {
  if (auto yieldOp = dyn_cast<acc::YieldOp>(user)) {
    if (auto reductionInitOp =
            dyn_cast_or_null<acc::ReductionInitOp>(user->getParentOp())) {
      assert(yieldOp.getNumOperands() == 1 &&
             "expected acc.reduction_init to yield exactly one operand");
      if (yieldOp.getOperand(0) == operand) {
        results.push_back(reductionInitOp.getResult());
        return true;
      }
    }
  }

  // The other operands of a view, such as offsets and sizes, do not reach its
  // result.
  if (auto viewLikeOp = dyn_cast<ViewLikeOpInterface>(user)) {
    if (viewLikeOp.getViewSource() == operand) {
      results.push_back(viewLikeOp.getViewDest());
      return true;
    }
    return false;
  }

  // A complete view covers the whole base entity, so it is the same storage.
  if (auto access = dyn_cast<acc::PartialEntityAccessOpInterface>(user);
      access && access.isCompleteView() && access.getBaseEntity() == operand) {
    llvm::append_range(results, user->getResults());
    return true;
  }

  // The results of a data clause operation stand for its variable.
  if (Value var = acc::getVar(user); var && var == operand) {
    llvm::append_range(results, user->getResults());
    return true;
  }

  // A pointer-like or mappable result of an operation without memory effects
  // is another handle on the operand, even when the operation is not
  // speculatable. A result of another type, such as an integer read from a
  // descriptor, is not.
  if (isMemoryEffectFree(user)) {
    bool foundHandle = false;
    for (Value result : user->getResults()) {
      Type resultType = result.getType();
      if (acc::isPointerLikeType(resultType) ||
          acc::isMappableType(resultType)) {
        results.push_back(result);
        foundHandle = true;
      }
    }
    if (foundHandle)
      return true;
  }

  return false;
}

bool acc::collectOtherAddressOfs(
    acc::AddressOfGlobalOpInterface addrOfIface, const SymbolTable &symTab,
    const SymbolUserMap *symbolUsers,
    SmallVectorImpl<acc::AddressOfGlobalOpInterface> &otherAddrOfs) {
  auto globalVar = dyn_cast_or_null<acc::GlobalVariableOpInterface>(
      symTab.lookup(addrOfIface.getSymbol().getLeafReference().getValue()));
  if (!globalVar || !globalVar.hasLocalLinkage())
    return false;

  SmallVector<Operation *> users;
  if (symbolUsers) {
    if (!symbolUsers->areAllUsesVisible(globalVar.getOperation()))
      return false;
    llvm::append_range(users, symbolUsers->getUsers(globalVar.getOperation()));
  } else {
    std::optional<SymbolTable::UseRange> uses =
        SymbolTable::getSymbolUses(globalVar.getOperation(), symTab.getOp());
    if (!uses)
      return false;
    for (const SymbolTable::SymbolUse &use : *uses)
      users.push_back(use.getUser());
  }

  for (Operation *user : users) {
    auto otherAddrOf = dyn_cast<acc::AddressOfGlobalOpInterface>(user);
    // The global itself may be among the users. Any other user that is not an
    // address-of may let the address escape.
    if (!otherAddrOf && user != globalVar.getOperation())
      return false;
    if (otherAddrOf && otherAddrOf.getOperation() != addrOfIface.getOperation())
      otherAddrOfs.push_back(otherAddrOf);
  }
  return true;
}

Value acc::findAllocationRoot(Value v, const SymbolTable *symTab,
                              const SymbolUserMap *symbolUsers) {
  while (true) {
    Operation *op = v.getDefiningOp();
    if (!op)
      return nullptr;

    // A global with local linkage whose every address-of is in this function
    // behaves as a local allocation.
    if (symTab) {
      if (auto addrOfIface = dyn_cast<acc::AddressOfGlobalOpInterface>(op)) {
        SmallVector<acc::AddressOfGlobalOpInterface> addrOfs;
        if (!acc::collectOtherAddressOfs(addrOfIface, *symTab, symbolUsers,
                                         addrOfs))
          return nullptr;
        auto containingFunc = op->getParentOfType<FunctionOpInterface>();
        if (!containingFunc ||
            llvm::any_of(addrOfs, [&](acc::AddressOfGlobalOpInterface other) {
              return other->getParentOfType<FunctionOpInterface>() !=
                     containingFunc;
            }))
          return nullptr;
        return v;
      }
    }

    if (auto reductionInitOp = dyn_cast<acc::ReductionInitOp>(op)) {
      Operation *terminator =
          reductionInitOp.getRegion().empty()
              ? nullptr
              : reductionInitOp.getRegion().front().getTerminator();
      auto yieldOp = dyn_cast_or_null<acc::YieldOp>(terminator);
      assert(yieldOp && yieldOp.getNumOperands() == 1 &&
             "expected acc.reduction_init region to yield exactly one operand");
      v = yieldOp.getOperand(0);
      continue;
    }

    if (auto memEffects = dyn_cast<MemoryEffectOpInterface>(op)) {
      SmallVector<MemoryEffects::EffectInstance> effects;
      memEffects.getEffects(effects);
      if (llvm::any_of(effects, [&](const MemoryEffects::EffectInstance &e) {
            return isa<MemoryEffects::Allocate>(e.getEffect()) &&
                   e.getValue() == v;
          }))
        return v;
    }

    // Use the interface method rather than acc::getBaseEntity, which does not
    // look through a complete view.
    if (auto entity = dyn_cast<acc::PartialEntityAccessOpInterface>(op)) {
      v = entity.getBaseEntity();
      continue;
    }

    if (auto viewLikeOp = dyn_cast<ViewLikeOpInterface>(op)) {
      v = viewLikeOp.getViewSource();
      continue;
    }

    return nullptr;
  }
}

std::optional<acc::FirstprivateRecipeOp> acc::getOrCreateFirstprivateRecipe(
    OpBuilder &builder, Location loc, ModuleOp module, StringRef recipeName,
    Value var, StringRef varName, ValueRange bounds) {
  if (auto existing = module.lookupSymbol<FirstprivateRecipeOp>(recipeName)) {
    return existing;
  }

  // A recipe is a module-level symbol. The builder may point inside a
  // function, where it cannot be inserted.
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(module.getBody());
  return FirstprivateRecipeOp::createAndPopulate(builder, loc, recipeName, var,
                                                 varName, bounds);
}
