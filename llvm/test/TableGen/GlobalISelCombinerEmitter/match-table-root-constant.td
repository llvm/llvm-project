// RUN: llvm-tblgen -I %p/../../../include -gen-global-isel-combiner \
// RUN:     -combiners=MyCombiner %s | \
// RUN: FileCheck %s --implicit-check-not=GIR_MakeTempReg \
// RUN:     --implicit-check-not=GIR_ReplaceRegWithTempReg

include "llvm/Target/Target.td"
include "llvm/Target/GlobalISel/Combine.td"

def MyTargetISA : InstrInfo;
def MyTarget : Target { let InstructionSet = MyTargetISA; }

// A G_CONSTANT/G_FCONSTANT that redefines a def of the root with an untyped
// immediate is built in place. Each def is rebuilt at its own operand index.
def ReplaceWithConstant : GICombineRule<
  (defs root:$dst),
  (match (G_UADDO $dst, $carry, $x, 0)),
  (apply (G_CONSTANT $dst, -1),
         (G_CONSTANT $carry, 0))>;

def ReplaceWithFConstant : GICombineRule<
  (defs root:$dst),
  (match (G_FNEG $dst, $x)),
  (apply (G_FCONSTANT $dst, 0))>;

// GITypeOf the def is equivalent to an untyped immediate.
// See FPImmTypeOfFrac in match-table-imms.td for G_FCONSTANT.
def ReplaceWithConstantTypeOf : GICombineRule<
  (defs root:$dst),
  (match (G_ABS $dst, $x)),
  (apply (G_CONSTANT $dst, (GITypeOf<"$dst"> 1)))>;

def MyCombiner: GICombiner<"GenMyCombiner", [
  ReplaceWithConstant,
  ReplaceWithFConstant,
  ReplaceWithConstantTypeOf
]>;

// CHECK: // Combiner Rule #0: ReplaceWithConstant
// CHECK-NEXT: GIR_BuildConstantInPlace, /*InsnID*/0, /*OpIdx*/0, /*Val*/GIMT_Encode8(18446744073709551615u),
// CHECK-NEXT: GIR_BuildConstantInPlace, /*InsnID*/0, /*OpIdx*/1, /*Val*/GIMT_Encode8(0),
// CHECK-NEXT: GIR_EraseRootFromParent_Done,

// CHECK: // Combiner Rule #1: ReplaceWithFConstant
// CHECK-NEXT: GIR_BuildFConstantInPlace, /*InsnID*/0, /*OpIdx*/0, /*Val*/GIMT_Encode8(0),
// CHECK-NEXT: GIR_EraseRootFromParent_Done,

// CHECK: // Combiner Rule #2: ReplaceWithConstantTypeOf
// CHECK-NEXT: GIR_BuildConstantInPlace, /*InsnID*/0, /*OpIdx*/0, /*Val*/GIMT_Encode8(1),
// CHECK-NEXT: GIR_EraseRootFromParent_Done,
