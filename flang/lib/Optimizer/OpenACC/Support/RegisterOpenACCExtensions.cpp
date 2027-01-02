//===-- RegisterOpenACCExtensions.cpp -------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Registration for OpenACC extensions as applied to FIR dialect.
//
//===----------------------------------------------------------------------===//

#include "flang/Optimizer/OpenACC/Support/RegisterOpenACCExtensions.h"

#include "flang/Optimizer/Dialect/CUF/CUFDialect.h"
#include "flang/Optimizer/Dialect/CUF/CUFOps.h"
#include "flang/Optimizer/Dialect/FIRDialect.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIRDialect.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "flang/Optimizer/OpenACC/Support/FIROpenACCOpsInterfaces.h"
#include "flang/Optimizer/OpenACC/Support/FIROpenACCTypeInterfaces.h"
#include "mlir/Dialect/OpenACC/Extensions/AllExtensions.h"

namespace fir::acc {
template <typename... Ops>
static void attachAccStoreModels(mlir::MLIRContext &ctx) {
  (Ops::template attachInterface<AccStoreModel<Ops>>(ctx), ...);
}

void registerOpenACCExtensions(mlir::DialectRegistry &registry) {
  mlir::acc::registerAllExtensions(registry);
  registry.addExtension(+[](mlir::MLIRContext *ctx,
                            fir::FIROpsDialect *dialect) {
    fir::BoxType::attachInterface<OpenACCMappableModel<fir::BaseBoxType>>(*ctx);
    fir::ClassType::attachInterface<OpenACCMappableModel<fir::BaseBoxType>>(
        *ctx);
    fir::ReferenceType::attachInterface<
        OpenACCMappableModel<fir::ReferenceType>>(*ctx);
    fir::PointerType::attachInterface<OpenACCMappableModel<fir::PointerType>>(
        *ctx);
    fir::HeapType::attachInterface<OpenACCMappableModel<fir::HeapType>>(*ctx);

    fir::ReferenceType::attachInterface<
        OpenACCPointerLikeModel<fir::ReferenceType>>(*ctx);
    fir::PointerType::attachInterface<
        OpenACCPointerLikeModel<fir::PointerType>>(*ctx);
    fir::HeapType::attachInterface<OpenACCPointerLikeModel<fir::HeapType>>(
        *ctx);

    fir::LLVMPointerType::attachInterface<
        OpenACCPointerLikeModel<fir::LLVMPointerType>>(*ctx);

    fir::LogicalType::attachInterface<OpenACCReducibleLogicalModel>(*ctx);

    fir::ArrayCoorOp::attachInterface<
        PartialEntityAccessModel<fir::ArrayCoorOp>>(*ctx);
    fir::CoordinateOp::attachInterface<
        PartialEntityAccessModel<fir::CoordinateOp>>(*ctx);
    fir::DeclareOp::attachInterface<PartialEntityAccessModel<fir::DeclareOp>>(
        *ctx);
    fir::DeclareOp::attachInterface<
        OutlineIdentityOperandDeclareModel<fir::DeclareOp>>(*ctx);

    fir::StoreOp::attachInterface<StoreLikeModel>(*ctx);
    fir::CallOp::attachInterface<CallModel>(*ctx);
    fir::DispatchOp::attachInterface<DispatchCallModel>(*ctx);
    fir::AddrOfOp::attachInterface<AddressOfGlobalModel>(*ctx);
    fir::GlobalOp::attachInterface<GlobalVariableModel>(*ctx);

    fir::AllocaOp::attachInterface<IndirectGlobalAccessModel<fir::AllocaOp>>(
        *ctx);
    fir::EmboxOp::attachInterface<IndirectGlobalAccessModel<fir::EmboxOp>>(
        *ctx);
    fir::CreateBoxOp::attachInterface<
        IndirectGlobalAccessModel<fir::CreateBoxOp>>(*ctx);
    fir::ReboxOp::attachInterface<IndirectGlobalAccessModel<fir::ReboxOp>>(
        *ctx);
    fir::TypeDescOp::attachInterface<
        IndirectGlobalAccessModel<fir::TypeDescOp>>(*ctx);
    fir::UseStmtOp::attachInterface<IndirectGlobalAccessModel<fir::UseStmtOp>>(
        *ctx);

    // Attach OutlineRematerializationOpInterface to FIR operations that
    // produce synthetic types (shapes, field indices) which cannot be passed
    // as arguments to outlined regions and must be rematerialized inside.
    fir::ShapeOp::attachInterface<OutlineRematerializationModel<fir::ShapeOp>>(
        *ctx);
    fir::ShapeShiftOp::attachInterface<
        OutlineRematerializationModel<fir::ShapeShiftOp>>(*ctx);
    fir::ShiftOp::attachInterface<OutlineRematerializationModel<fir::ShiftOp>>(
        *ctx);
    fir::FieldIndexOp::attachInterface<
        OutlineRematerializationModel<fir::FieldIndexOp>>(*ctx);
    fir::ConvertOp::attachInterface<
        OutlineRematerializationModel<fir::ConvertOp>>(*ctx);
    fir::UndefOp::attachInterface<OutlineRematerializationModel<fir::UndefOp>>(
        *ctx);
    fir::SliceOp::attachInterface<OutlineRematerializationModel<fir::SliceOp>>(
        *ctx);
    fir::AbsentOp::attachInterface<
        OutlineRematerializationModel<fir::AbsentOp>>(*ctx);
  });

  // Register HLFIR operation interfaces
  registry.addExtension(
      +[](mlir::MLIRContext *ctx, hlfir::hlfirDialect *dialect) {
        hlfir::DesignateOp::attachInterface<
            PartialEntityAccessModel<hlfir::DesignateOp>>(*ctx);
        hlfir::DeclareOp::attachInterface<
            PartialEntityAccessModel<hlfir::DeclareOp>>(*ctx);
        hlfir::DeclareOp::attachInterface<
            OutlineIdentityOperandDeclareModel<hlfir::DeclareOp>>(*ctx);
      });

  // Register CUF operation interfaces
  registry.addExtension(+[](mlir::MLIRContext *ctx, cuf::CUFDialect *dialect) {
    cuf::KernelOp::attachInterface<OffloadRegionModel<cuf::KernelOp>>(*ctx);
  });

  // Attach FIR dialect interfaces to OpenACC operations.
  registry.addExtension(+[](mlir::MLIRContext *ctx,
                            mlir::acc::OpenACCDialect *dialect) {
    mlir::acc::LoopOp::attachInterface<OperationMoveModel<mlir::acc::LoopOp>>(
        *ctx);
    mlir::acc::KernelsOp::attachInterface<
        OperationMoveModel<mlir::acc::KernelsOp>>(*ctx);
    mlir::acc::ParallelOp::attachInterface<
        OperationMoveModel<mlir::acc::ParallelOp>>(*ctx);
    mlir::acc::SerialOp::attachInterface<
        OperationMoveModel<mlir::acc::SerialOp>>(*ctx);
    mlir::acc::ReductionInitOp::attachInterface<
        fir::acc::AccFortranObjectViewModel<mlir::acc::ReductionInitOp>>(*ctx);
    mlir::acc::UnwrapPrivateOp::attachInterface<
        fir::acc::AccFortranObjectViewModel<mlir::acc::UnwrapPrivateOp>>(*ctx);
    mlir::acc::MappedValueOp::attachInterface<
        fir::acc::AccFortranObjectViewModel<mlir::acc::MappedValueOp>>(*ctx);
    mlir::acc::ReductionCombineOp::attachInterface<
        fir::acc::ReductionCombineStoreModel>(*ctx);
    attachAccStoreModels<
        ACC_DATA_CLAUSE_OPS, ACC_COMPUTE_LOOP_AND_DATA_CONSTRUCT_OPS,
        mlir::acc::KernelEnvironmentOp, mlir::acc::ComputeRegionOp,
        mlir::acc::MapInfoOp, mlir::acc::AtomicReadOp, mlir::acc::AtomicWriteOp,
        mlir::acc::AtomicUpdateOp, mlir::acc::ReductionAccumulateOp,
        mlir::acc::ReductionAccumulateArrayOp>(*ctx);
  });

  registerAttrsExtensions(registry);
}

} // namespace fir::acc
