//===-- Passes.td - flang OpenMP pass definition -----------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef FORTRAN_OPTIMIZER_OPENMP_PASSES
#define FORTRAN_OPTIMIZER_OPENMP_PASSES

include "mlir/Pass/PassBase.td"

class FlangOpenMPPass<string passArg, string operation = "">
    : Pass<passArg, operation> {
  let cppNamespace = "::flangomp";
}

def MapInfoFinalizationPass
    : FlangOpenMPPass<"omp-map-info-finalization", "mlir::ModuleOp"> {
  let summary = "expands OpenMP MapInfo operations containing descriptors";
  let description = [{
    Expands MapInfo operations containing descriptor types into multiple
    MapInfo's for each pointer element in the descriptor that requires
    explicit individual mapping by the OpenMP runtime.
  }];
  let dependentDialects = ["mlir::omp::OpenMPDialect"];
}

def MapsForPrivatizedSymbolsPass
    : FlangOpenMPPass<"omp-maps-for-privatized-symbols", "mlir::func::FuncOp"> {
  let summary = "Creates MapInfoOp instances for privatized symbols when needed";
  let description = [{
    Adds omp.map.info operations for privatized symbols on omp.target ops
    In certain situations, such as when an allocatable is privatized, its
    descriptor is needed in the alloc region of the privatizer. This results
    in the use of the descriptor inside the target region. As such, the
    descriptor then needs to be mapped. This pass adds such MapInfoOp operations.
  }];
  let dependentDialects = ["mlir::omp::OpenMPDialect"];
}

def DoConcurrentConversionPass : FlangOpenMPPass<"omp-do-concurrent-conversion", "mlir::ModuleOp"> {
  let summary = "Map `DO CONCURRENT` loops to OpenMP worksharing loops.";

  let description = [{ This is an experimental pass to map `DO CONCURRENT` loops
     to their correspnding equivalent OpenMP worksharing constructs.

     For now the following is supported:
       - Mapping simple loops to `parallel do`.

     Still TODO:
       - More extensive testing.
  }];

  let dependentDialects = ["mlir::omp::OpenMPDialect"];

  let options = [
    Option<"mapTo", "map-to",
           "flangomp::DoConcurrentMappingKind",
           /*default=*/"flangomp::DoConcurrentMappingKind::DCMK_None",
           "Try to map `do concurrent` loops to OpenMP [none|host|device]",
           [{::llvm::cl::values(
               clEnumValN(flangomp::DoConcurrentMappingKind::DCMK_None,
                          "none", "Do not lower `do concurrent` to OpenMP"),
               clEnumValN(flangomp::DoConcurrentMappingKind::DCMK_Host,
                          "host", "Lower to run in parallel on the CPU"),
               clEnumValN(flangomp::DoConcurrentMappingKind::DCMK_Device,
                          "device", "Lower to run in parallel on the GPU")
           )}]>,
  ];
}

def LowerNontemporalPass : FlangOpenMPPass<"lower-nontemporal", "mlir::func::FuncOp"> {
  let summary =
      "Adds nontemporal attribute to loads and stores performed on "
      "the list items specified in the nontemporal clause of omp.simd.";
  let dependentDialects = ["mlir::omp::OpenMPDialect"];
}

// Needs to be scheduled on Module as we create functions in it
def LowerWorkshare : FlangOpenMPPass<"lower-workshare", "::mlir::ModuleOp"> {
  let summary = "Lower workshare construct";
}

def LowerWorkdistribute : FlangOpenMPPass<"lower-workdistribute", "::mlir::ModuleOp"> {
  let summary = "Lower workdistribute construct";
}

def GenericLoopConversionPass
    : FlangOpenMPPass<"omp-generic-loop-conversion", "mlir::func::FuncOp"> {
  let summary = "Converts OpenMP generic `omp.loop` to semantically "
                "equivalent OpenMP ops";
  let description = [{
     Rewrites `omp.loop` ops to their semantically equivalent nest of ops. The
     rewrite depends on the nesting/combination structure of the `loop` op
     within its surrounding context as well as its `bind` clause value.

     We assume for now that all `omp.loop` ops will occur inside `FuncOp`'s. This
     will most likely remain the case in the future; even if, for example, we 
     need a loop in copying data for a `firstprivate` variable, this loop will
     be nested in a constructor, an overloaded operator, or a runtime function.
  }];
  let dependentDialects = [
    "mlir::omp::OpenMPDialect"
  ];
}

def SimdOnlyPass : FlangOpenMPPass<"omp-simd-only", "mlir::ModuleOp"> {
  let summary = "Filters out non-simd OpenMP constructs";
  let dependentDialects = ["mlir::omp::OpenMPDialect"];
}

def AutomapToTargetDataPass
    : FlangOpenMPPass<"omp-automap-to-target-data", "::mlir::ModuleOp"> {
  let summary = "Insert OpenMP target data operations for AUTOMAP variables";
  let description = [{
    Inserts `omp.target_enter_data` and `omp.target_exit_data` operations to
    map variables marked with the `AUTOMAP` modifier when their allocation
    or deallocation is detected in the FIR.
  }];
  let dependentDialects = ["mlir::omp::OpenMPDialect"];
}

def IndirectCallLookupPass
    : FlangOpenMPPass<"omp-indirect-call-lookup", "mlir::ModuleOp"> {
  let summary = "Route GPU indirect calls with unknown callees through the "
                "OpenMP indirect-call lookup runtime function.";
  let dependentDialects = [
    "mlir::func::FuncDialect",
    "fir::FIROpsDialect"
  ];
}

def DeviceThreadprivateRemovalPass
    : FlangOpenMPPass<"omp-device-threadprivate-removal", "::mlir::ModuleOp"> {
  let summary = "Remove threadprivate operations from target device code";
  let description = [{
    Threadprivate variables cannot be translated for a target device.
    Semantics diagnoses accesses in target regions and in procedures that are
    explicitly or implicitly declare target, based on the calls it can see.
    Other code that passed the semantic checks may still contain
    `omp.threadprivate` operations, e.g. for variables of a used module that
    are never accessed, or in procedures that only become implicitly declare
    target through calls that are not visible to semantics.

    The effect of an access to a threadprivate variable in a target region is
    unspecified. This pass replaces each `omp.threadprivate` operation in
    target device code by the original variable, so such accesses refer to
    the variable's storage on the device. It must run after implicit
    `declare_target` information has been propagated.

    The pass only has an effect when compiling for a target device.
  }];
}

def UnimplementedDeviceCheckPass
    : FlangOpenMPPass<"omp-unimplemented-device-check", "::mlir::ModuleOp"> {
  let summary = "Report not-yet-implemented situations on target device code";
  let description = [{
    This pass is for not-yet-implemented cases that neither Flang lowering nor
    MLIR to LLVM IR translation can properly identify. In particular, it should
    be used to detect situations that meet all the following:
      1. They are supported on the host but not on the device. Then, it cannot
      be checked during Flang lowering because implicit `declare_target`
      information hasn't been propagated yet.
      2. They need to use FIR operations or types to be reliably detected.
      Otherwise, `checkImplementationStatus()` in OpenMP MLIR to LLVM IR
      translation is the preferred location of the check.
  }];
}

#endif //FORTRAN_OPTIMIZER_OPENMP_PASSES
