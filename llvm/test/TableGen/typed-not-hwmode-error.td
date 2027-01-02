// RUN: not llvm-tblgen -gen-dag-isel -I %p/../../include -I %p/Common %s -o /dev/null 2>&1 | FileCheck %s

include "llvm/Target/Target.td"
include "GlobalISelEmitterCommon.td"

def HasVectorMode : Predicate<"Subtarget->hasVectorMode()">;
def VectorMode : HwMode<[HasVectorMode]>;
def ModeVT : ValueTypeByHwMode<[DefaultMode, VectorMode], [i32, v2i16]>;
def ModeRegInfo : RegInfoByHwMode<[DefaultMode, VectorMode],
                                   [RegInfo<32, 32, 32>, RegInfo<32, 32, 32>]>;
def ModeReg : RegisterClass<"MyTarget", [ModeVT], 32, (add R0)> {
  let RegInfos = ModeRegInfo;
}

// CHECK: :[[@LINE+2]]:5: error: In MixedModeNOT: immAllOnes requires a
// CHECK-SAME: consistently scalar or vector type across hardware modes
def MixedModeNOT : I<(outs ModeReg:$dst), (ins ModeReg:$src),
                     [(set ModeVT:$dst, (not ModeVT:$src))]>;
