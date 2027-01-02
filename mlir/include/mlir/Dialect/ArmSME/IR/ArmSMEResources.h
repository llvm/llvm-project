//===- ArmSMEResources.h - ArmSME side-effect resources ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the side-effect resources for the ArmSME dialect in MLIR.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_ARMSME_IR_ARMSMERESOURCES_H
#define MLIR_DIALECT_ARMSME_IR_ARMSMERESOURCES_H

#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/TypeID.h"

namespace mlir::arm_sme {
/// The ZA array register read and written by SME operations.
struct ZAResource
    : public SideEffects::Resource::Base<ZAResource,
                                         SideEffects::DefaultResource> {
  StringRef getName() const final { return "ZA"; }
  Resource *getParent() const override {
    return SideEffects::DefaultResource::get();
  }
  bool isAddressable() const override { return false; }
};
} // namespace mlir::arm_sme

MLIR_DECLARE_EXPLICIT_TYPE_ID(mlir::arm_sme::ZAResource)

#endif // MLIR_DIALECT_ARMSME_IR_ARMSMERESOURCES_H
