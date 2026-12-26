// RUN: llvm-tblgen -gen-dag-isel -I %p/../../include -I %p/Common %s | FileCheck %s --check-prefix=DAG
// RUN: llvm-tblgen -gen-global-isel -optimize-match-table=false -I %p/../../include -I %p/Common %s | FileCheck %s --check-prefix=GISEL

include "llvm/Target/Target.td"
include "GlobalISelEmitterCommon.td"

// DAG-DAG: OPC_CheckChild1Integer, 127/*-1*/
// DAG-DAG: OPC_CheckImmAllOnesV

// GISEL-DAG: GIM_CheckConstantInt8, /*MI*/0, /*Op*/2, 255,
// GISEL-DAG: GIM_CheckIsBuildVectorAllOnes, /*MI*/1,
foreach vt = [i32, v4i32] in {
  defvar rc = !if(vt.isVector, VecReg128, GPR32);
  def NOT_#vt : I<(outs rc:$dst), (ins rc:$src),
                  [(set vt:$dst, (not vt:$src))]>;
}
