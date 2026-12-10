; Issue: https://github.com/llvm/llvm-project/issues/29043
; PR: https://github.com/llvm/llvm-project/pull/216253
; RUN: rm -rf %t && split-file --leading-lines %s %t

;--- int.ll
; RUN: not llvm-as %t/int.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=INT --implicit-check-not="error:"
@g = constant <2 x i16> <123, 456>
; INT: [[#@LINE-1]]:{{[0-9]+}}: error: constant vector elements must begin with a type

;--- float.ll
; RUN: not llvm-as %t/float.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=FLOAT --implicit-check-not="error:"
@g = constant <2 x float> <1.0, 2.0>
; FLOAT: [[#@LINE-1]]:{{[0-9]+}}: error: constant vector elements must begin with a type

;--- hexfloat.ll
; RUN: not llvm-as %t/hexfloat.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=HEXFLOAT --implicit-check-not="error:"
@g = constant <2 x double> <0x3FF0000000000000, 0x4000000000000000>
; HEXFLOAT: [[#@LINE-1]]:{{[0-9]+}}: error: constant vector elements must begin with a type

;--- fp128.ll
; RUN: not llvm-as %t/fp128.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=FP128 --implicit-check-not="error:"
@g = constant <2 x fp128> <0xL00000000000000003FFF000000000000, 0xL00000000000000004000000000000000>
; FP128: [[#@LINE-1]]:{{[0-9]+}}: error: constant vector elements must begin with a type

;--- later.ll
; RUN: not llvm-as %t/later.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=LATER --implicit-check-not="error:"
@g = constant <2 x i16> <i16 1, 2>
; LATER: [[#@LINE-1]]:{{[0-9]+}}: error: constant vector elements must begin with a type

;--- repeat.ll
; RUN: not llvm-as %t/repeat.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=REPEAT --implicit-check-not="error:"
@g = constant <2 x i16> <<2 x i16> 5, <2 x i16> 6>
; REPEAT: [[#@LINE-1]]:{{[0-9]+}}: error: unexpected vector type; constant vector elements should not repeat the type

;--- add.ll
; RUN: not llvm-as %t/add.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=ADD --implicit-check-not="error:"
define <2 x i16> @test(<2 x i16> %in) {
entry:
  %arst = add <2 x i16> %in,
      <2 x i16> <i16 123, i16 456>
      ; ADD: [[#@LINE-1]]:{{[0-9]+}}: error: constant vector elements must begin with a type
  ret <2 x i16> %arst
}
