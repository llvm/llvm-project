//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Registration for OpenACC extensions as applied to CIR dialect.
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/OpenACC/RegisterOpenACCExtensions.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/IR/CIRTypes.h"
#include "clang/CIR/Dialect/OpenACC/CIROpenACCOpsInterfaces.h"
#include "clang/CIR/Dialect/OpenACC/CIROpenACCTypeInterfaces.h"

namespace cir::acc {

void registerOpenACCExtensions(mlir::DialectRegistry &registry) {
  registry.addExtension(+[](mlir::MLIRContext *ctx, cir::CIRDialect *dialect) {
    cir::PointerType::attachInterface<
        OpenACCPointerLikeModel<cir::PointerType>>(*ctx);

    cir::GetMemberOp::attachInterface<
        PartialEntityAccessModel<cir::GetMemberOp>>(*ctx);
    cir::GetElementOp::attachInterface<
        PartialEntityAccessModel<cir::GetElementOp>>(*ctx);
    cir::GetRuntimeMemberOp::attachInterface<
        PartialEntityAccessModel<cir::GetRuntimeMemberOp>>(*ctx);
    cir::ComplexRealPtrOp::attachInterface<
        PartialEntityAccessModel<cir::ComplexRealPtrOp>>(*ctx);
    cir::ComplexImagPtrOp::attachInterface<
        PartialEntityAccessModel<cir::ComplexImagPtrOp>>(*ctx);

    cir::GetGlobalOp::attachInterface<AddressOfGlobalModel>(*ctx);
    cir::GlobalOp::attachInterface<GlobalVariableModel>(*ctx);

    cir::StructType::attachInterface<
        mlir::MemRefElementTypeInterface::Model<cir::StructType>>(*ctx);
    cir::UnionType::attachInterface<
        mlir::MemRefElementTypeInterface::Model<cir::UnionType>>(*ctx);
  });
}

} // namespace cir::acc
