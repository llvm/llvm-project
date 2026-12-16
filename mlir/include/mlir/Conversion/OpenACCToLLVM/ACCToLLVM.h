//===- ACCToLLVM.h - Convert OpenACC to LLVM dialect ------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_CONVERSION_OPENACCTOLLVM_ACCTOLLVM_H
#define MLIR_CONVERSION_OPENACCTOLLVM_ACCTOLLVM_H

#include "mlir/Dialect/OpenACC/OpenACCRuntimeUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Value.h"

#include <functional>
#include <memory>

namespace mlir {
class ConversionTarget;
class LLVMTypeConverter;
class Operation;
class Pass;
class RewritePatternSet;
class Region;
class SymbolTable;

namespace acc {
class OpenACCSupport;
} // namespace acc
} // namespace mlir

#define GEN_PASS_DECL_CONVERTACCTOLLVMPASS
#include "mlir/Conversion/Passes.h.inc"

namespace mlir {
/// Configure conversion legality for OpenACC executable directives lowered to
/// runtime calls.
void configureACCExecutableDirectiveConversionLegality(
    ConversionTarget &target);

/// Populate patterns that lower OpenACC executable directives (init, shutdown,
/// wait, set) to LLVM runtime calls. The runtime declarations and globals the
/// patterns add are created in \p globalSymbolRegion and registered in
/// \p symbolTable.
void populateACCExecutableDirectivePatterns(
    LLVMTypeConverter &converter, RewritePatternSet &patterns,
    Region &globalSymbolRegion, SymbolTable &symbolTable,
    const acc::ACCRuntimeCallConfig &config = {});

/// Returns the address operand of a dialect-specific load operation. Used when
/// moving capture/update dependencies into a cmpxchg loop. Patterns already
/// recognize `llvm.load` and `memref.load`; this callback covers other dialect
/// specific loads.
using ACCAtomicLoadAddressCallback = std::function<Value(Operation *)>;

/// Configure conversion legality for OpenACC atomic operations.
void configureACCAtomicConversionLegality(ConversionTarget &target);

/// Populate patterns that lower OpenACC atomic operations to LLVM dialect.
void populateACCAtomicPatterns(const LLVMTypeConverter &converter,
                               RewritePatternSet &patterns,
                               acc::OpenACCSupport &accSupport,
                               ACCAtomicLoadAddressCallback getLoadAddress = {},
                               StringRef syncScope = {});

/// Configure conversion legality for OpenACC data directives.
void configureACCDataDirectiveConversionLegality(ConversionTarget &target);

/// Populate patterns that lower OpenACC data directives (`acc.data`,
/// `enter_data`, `exit_data`, `update`, `declare_enter`, `declare_exit`) to
/// `__tgt_acc_data_*`, `__tgt_acc_declare`, and `__tgt_acc_mirror_*` runtime
/// calls. Clauses that can be repeated per device type are taken from the ones
/// that apply to \p clauseDeviceType. The runtime declarations and globals the
/// patterns add are created in \p globalSymbolRegion and registered in
/// \p symbolTable.
void populateACCDataDirectivePatterns(
    LLVMTypeConverter &converter, RewritePatternSet &patterns,
    acc::OpenACCSupport &accSupport, Region &globalSymbolRegion,
    SymbolTable &symbolTable, const acc::ACCRuntimeCallConfig &config = {},
    acc::DeviceType clauseDeviceType = acc::DeviceType::None);

/// Configure conversion legality for the OpenACC `host_data` construct.
void configureACCHostDataConversionLegality(ConversionTarget &target);

/// Populate patterns that lower the OpenACC `host_data` construct to runtime
/// calls, one per `use_device` clause, so that the body of the construct works
/// on device addresses. The runtime declarations and globals the patterns add
/// are created in \p globalSymbolRegion and registered in \p symbolTable.
void populateACCHostDataPatterns(LLVMTypeConverter &converter,
                                 RewritePatternSet &patterns,
                                 Region &globalSymbolRegion,
                                 SymbolTable &symbolTable,
                                 const acc::ACCRuntimeCallConfig &config = {});

/// Configure conversion legality for `acc.kernel_environment`. The
/// `gpu.launch_func` operations it contains are lowered together with it.
void configureACCKernelLaunchConversionLegality(ConversionTarget &target);

/// Populate patterns that lower an `acc.kernel_environment` and all
/// `gpu.launch_func` operations in its body together. The environment becomes
/// an implicit data region and each launch becomes `__tgt_acc_kernel`. The
/// async and wait clauses are taken from the ones that apply to
/// \p clauseDeviceType. The runtime calls are made for the default device type.
void populateACCKernelLaunchPatterns(
    LLVMTypeConverter &converter, RewritePatternSet &patterns,
    acc::OpenACCSupport &accSupport, Region &globalSymbolRegion,
    SymbolTable &symbolTable, const acc::ACCRuntimeCallConfig &config = {},
    acc::DeviceType clauseDeviceType = acc::DeviceType::None);

/// Configure conversion legality for `acc.alloc` and `acc.free`.
void configureACCAllocConversionLegality(ConversionTarget &target);

/// Populate patterns that lower `acc.alloc` to `__tgt_acc_alloc` and
/// `acc.free` to `__tgt_acc_free`. For type-based allocations, the element
/// size is queried via `accSupport.getTypeSizeAndAlignment` and multiplied by
/// any count operands; for size-based allocations, the byte count operand is
/// used directly. The async clause is lowered as the runtime queue, and the
/// runtime calls are made for the default device type.
void populateACCAllocPatterns(
    const LLVMTypeConverter &converter, RewritePatternSet &patterns,
    acc::OpenACCSupport &accSupport, Region &globalSymbolRegion,
    SymbolTable &symbolTable,
    const acc::ACCRuntimeCallConfig &runtimeConfig = {});

/// Populate the patterns that remove OpenACC data clause operations once the
/// constructs holding them have turned their mappings into runtime calls. A
/// data entry operation is replaced by the address of the object it named, and
/// a data exit or bounds operation is erased. Clause operations whose result
/// is not that address stay with the construct that holds them.
///
/// A conversion has to populate these only once every construct holding such a
/// clause operation is lowered in the same conversion, as the mappings would
/// otherwise be lost.
void populateACCDataClauseOpPatterns(
    LLVMTypeConverter &converter, RewritePatternSet &patterns,
    acc::OpenACCSupport &accSupport, Region &globalSymbolRegion,
    SymbolTable &symbolTable, const acc::ACCRuntimeCallConfig &config = {});
} // namespace mlir

#endif // MLIR_CONVERSION_OPENACCTOLLVM_ACCTOLLVM_H
