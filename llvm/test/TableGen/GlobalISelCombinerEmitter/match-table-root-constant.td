// RUN: llvm-tblgen -I %p/../../../include -gen-global-isel-combiner \
// RUN:     -combiners=MyCombiner %s | \
// RUN: FileCheck %s --implicit-check-not=GIR_MakeTempReg \
// RUN:     --implicit-check-not=GIR_ReplaceRegWithTempReg

include "llvm/Target/Target.td"
include "llvm/Target/GlobalISel/Combine.td"

def MyTargetISA : InstrInfo;
def MyTarget : Target { let InstructionSet = MyTargetISA; }

// A G_CONSTANT that redefines a def of the root, using GITypeOf that def, is
// built in place. Each def is rebuilt at its own operand index.
// See FPImmTypeOfFrac in match-table-imms.td for G_FCONSTANT.
def ReplaceWithConstant : GICombineRule<
  (defs root:$dst),
  (match (G_UADDO $dst, $carry, $x, 0)),
  (apply (G_CONSTANT $dst, (GITypeOf<"$dst"> -1)),
         (G_CONSTANT $carry, (GITypeOf<"$carry"> 0)))>;

def MyCombiner: GICombiner<"GenMyCombiner", [
  ReplaceWithConstant
]>;

// CHECK: // Combiner Rule #0: ReplaceWithConstant
// CHECK-NEXT: GIR_BuildConstantInPlace, /*InsnID*/0, /*OpIdx*/0, /*Val*/GIMT_Encode8(18446744073709551615u),
// CHECK-NEXT: GIR_BuildConstantInPlace, /*InsnID*/0, /*OpIdx*/1, /*Val*/GIMT_Encode8(0),
// CHECK-NEXT: GIR_EraseRootFromParent_Done,
