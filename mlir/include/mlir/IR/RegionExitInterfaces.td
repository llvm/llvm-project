//===- RegionExitInterfaces.td - Region exit interfaces ----*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_IR_REGIONEXITINTERFACES
#define MLIR_IR_REGIONEXITINTERFACES

include "mlir/IR/OpBase.td"

// Propagates a region exit to an ancestor receiver. Each intermediate op must
// be registered and carry this trait. The trait verifier checks for regions;
// the receiver's region-branch verifier checks RegionBranchOpInterface on
// intermediate propagators along incoming exit paths.
def PropagatesRegionExits : NativeOpTrait<"PropagatesRegionExits">;

// This receiver accepts region exits from the listed terminator operations.
class AcceptsRegionExitTerminators<list<string> ops>
    : ParamNativeOpTrait<"AcceptsRegionExitTerminators",
                         !interleave(ops, ", ")>;

def RegionExitReceiverOpInterface
    : OpInterface<"RegionExitReceiverOpInterface"> {
  let description = [{
    Interface for operations that receive a region exit requested by a nested
    `RegionExitTerminatorOpInterface` terminator (e.g. `scf.break` or
    `scf.continue` are such terminators; `scf.loop` is the receiver). When a
    terminator targets an ancestor receiver, every intermediate op must be
    registered and carry the `PropagatesRegionExits` trait. The terminator may
    identify the receiver with any dialect-defined mechanism, such as a builtin
    token value, an attribute, or a symbolic relationship to an enclosing
    operation. Receivers also implement `RegionBranchOpInterface` to describe
    their edges.
  }];
  let cppNamespace = "::mlir";

  let methods = [
    InterfaceMethod<
      /*desc=*/[{
        Append the region-exit terminators that may target this receiver.
        The default walks nested regions through propagators and receivers.
        Token-based receivers can instead enumerate their token's users.
      }],
      /*retTy=*/"void",
      /*methodName=*/"getExitPredecessors",
      /*args=*/(ins "::llvm::SmallVectorImpl<::mlir::Operation *> &":$predecessors),
      /*methodBody=*/[{}],
      /*defaultImplementation=*/[{
        ::mlir::getRegionExitPredecessors($_op, predecessors);
      }]
    >,
    StaticInterfaceMethod<
      /*desc=*/[{
        Return true if this operation accepts the given terminator operation
        as a region-exit predecessor. This can be implemented through the
        `AcceptsRegionExitTerminators<[...]>` trait. Otherwise, provide an
        explicit implementation (e.g. `return true;` to accept all, or a type
        check to restrict).
      }],
      /*retTy=*/"bool",
      /*methodName=*/"acceptsTerminator",
      /*args=*/(ins "Operation *":$terminator)
    >
  ];
}

def RegionExitTerminatorOpInterface
    : OpInterface<"RegionExitTerminatorOpInterface"> {
  let description = [{
    Interface for terminators that leave their current region and identify
    potential ancestor receivers using a dialect-defined mechanism. Receivers
    implement `RegionExitReceiverOpInterface`. Operations such as `scf.break`
    and `scf.continue` implement this interface; ordinary region returns such
    as `scf.yield` use `RegionBranchTerminatorOpInterface` alone.
  }];
  let cppNamespace = "::mlir";

  let methods = [
    InterfaceMethod<
      /*desc=*/[{
        Append the operations that may receive this region-terminating control
        flow event. Targets must be non-null ancestor operations implementing
        `RegionExitReceiverOpInterface`. This set must be a sound
        over-approximation: it must contain every possible target in every
        defined execution.
        Omitting a defined target makes control-flow analyses unsound. Dialects
        may exclude choices whose execution has undefined behavior.
      }],
      /*retTy=*/"void",
      /*methodName=*/"getPotentialTargets",
      /*args=*/(ins "::llvm::SmallVectorImpl<::mlir::Operation *> &":$targets),
      /*methodBody=*/[{}]
    >
  ];

  let verify = [{
    static_assert(ConcreteOp::template hasTrait<OpTrait::IsTerminator>(),
                  "expected operation to be a terminator");
    return success();
  }];
}

#endif // MLIR_IR_REGIONEXITINTERFACES
