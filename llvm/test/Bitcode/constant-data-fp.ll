; RUN: llvm-as < %s | llvm-dis | FileCheck %s
; RUN: llvm-as < %s | llvm-bcanalyzer -dump | FileCheck %s --check-prefix=BC

; FP constant data is written as zero-extended bit patterns and read back
; exactly, including -0.0, denormals and NaN payloads.

; CHECK: @half.arr = constant [4 x half] [half -0.000000e+00, half 5.960460e-08, half +snan(0x1), half -nan(0x1FF)]
; BC-DAG: <DATA op0=32768 op1=1 op2=31745 op3=65535/>
@half.arr = constant [4 x half] [half f0x8000, half f0x0001, half f0x7C01, half f0xFFFF]

; CHECK: @bfloat.vec = constant <4 x bfloat> <bfloat -0.000000e+00, bfloat 9.183550e-41, bfloat +snan(0x1), bfloat -nan(0x3F)>
; BC-DAG: <DATA op0=32768 op1=1 op2=32641 op3=65535/>
@bfloat.vec = constant <4 x bfloat> <bfloat f0x8000, bfloat f0x0001, bfloat f0x7F81, bfloat f0xFFFF>

; CHECK: @float.arr = constant [4 x float] [float -0.000000e+00, float 1.401300e-45, float +snan(0x1), float -nan(0x3FFFFF)]
; BC-DAG: <DATA op0=2147483648 op1=1 op2=2139095041 op3=4294967295/>
@float.arr = constant [4 x float] [float f0x80000000, float f0x00000001, float f0x7F800001, float f0xFFFFFFFF]

; CHECK: @double.vec = constant <4 x double> <double -0.000000e+00, double 4.940660e-324, double +snan(0x1), double -nan(0x7FFFFFFFFFFFF)>
; BC-DAG: <DATA op0=-9223372036854775808 op1=1 op2=9218868437227405313 op3=-1/>
@double.vec = constant <4 x double> <double f0x8000000000000000, double f0x0000000000000001, double f0x7FF0000000000001, double f0xFFFFFFFFFFFFFFFF>
