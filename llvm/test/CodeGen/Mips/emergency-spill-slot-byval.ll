; RUN: split-file %s %t
; RUN: llc -mtriple=mipsel < %t/o32.ll | FileCheck %s --check-prefix=O32
; RUN: llc -mtriple=mips64el -target-abi=n64 < %t/n64.ll \
; RUN:   | FileCheck %s --check-prefix=N64
; RUN: llc -mtriple=mips64el -target-abi=n32 < %t/n32.ll \
; RUN:   | FileCheck %s --check-prefix=N32
; RUN: llc -mtriple=mipsel -mcpu=mips32r5 -mattr=+msa,+fp64,+nan2008 \
; RUN:   < %t/msa.ll | FileCheck %s --check-prefix=MSA
; RUN: llc -mtriple=mips64el -target-abi=n64 < %t/n64-split.ll \
; RUN:   | FileCheck %s --check-prefix=N64-SPLIT
; RUN: llc -mtriple=mips64el -target-abi=n32 < %t/n32-split.ll \
; RUN:   | FileCheck %s --check-prefix=N32-SPLIT

; A byval argument at offset 0 must be counted in the stack size estimate.
; Otherwise no emergency spill slot is created for a store to it that needs a
; scratch register while every GPR is in use.

; O32-LABEL: f:
; O32:       #NO_APP
; O32-NEXT:  sw [[R:\$[0-9]+]], 16($sp)
; O32-NEXT:  lui [[R]], 1
; O32-NEXT:  addu [[R]], $sp, [[R]]
; O32-NEXT:  sw $zero, -32684([[R]])
; O32-NEXT:  lw [[R]], 16($sp)

; N64-LABEL: f:
; N64:       #NO_APP
; N64-NEXT:  sd [[R:\$[0-9]+]], 0($sp)
; N64-NEXT:  lui [[R]], 1
; N64-NEXT:  daddu [[R]], $sp, [[R]]
; N64-NEXT:  sw $zero, -32712([[R]])
; N64-NEXT:  ld [[R]], 0($sp)

; N32-LABEL: f:
; N32:       #NO_APP
; N32-NEXT:  sw [[R:\$[0-9]+]], 0($sp)
; N32-NEXT:  lui [[R]], 1
; N32-NEXT:  addu [[R]], $sp, [[R]]
; N32-NEXT:  sw $zero, -32712([[R]])
; N32-NEXT:  lw [[R]], 0($sp)

; MSA-LABEL: f:
; MSA:       #NO_APP
; MSA-NEXT:  sw [[R:\$[0-9]+]], 16($sp)
; MSA-NEXT:  addiu [[R]], $fp, 576
; MSA-NEXT:  st.b $w0, 0([[R]])
; MSA-NEXT:  lw [[R]], 16($sp)

; A byval argument split between registers and the stack starts at a negative
; offset on N32/N64.

; N64-SPLIT-LABEL: f:
; N64-SPLIT:       #NO_APP
; N64-SPLIT-NEXT:  sd [[R:\$[0-9]+]], 0($sp)
; N64-SPLIT-NEXT:  lui [[R]], 1
; N64-SPLIT-NEXT:  daddu [[R]], $sp, [[R]]
; N64-SPLIT-NEXT:  sw $zero, -32424([[R]])
; N64-SPLIT-NEXT:  ld [[R]], 0($sp)

; N32-SPLIT-LABEL: f:
; N32-SPLIT:       #NO_APP
; N32-SPLIT-NEXT:  sw [[R:\$[0-9]+]], 0($sp)
; N32-SPLIT-NEXT:  lui [[R]], 1
; N32-SPLIT-NEXT:  addu [[R]], $sp, [[R]]
; N32-SPLIT-NEXT:  sw $zero, -32424([[R]])
; N32-SPLIT-NEXT:  lw [[R]], 0($sp)

;--- o32.ll
%struct.S = type { [64 x i32] }

declare void @g(ptr)

%R = type {i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
            i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
            i32}

define void @f(ptr byval(%struct.S) align 4 %s) {
  %buf = alloca [32536 x i8], align 4
  call void @g(ptr %buf)
  %t = call %R asm sideeffect "", "=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r"()
  %p = getelementptr i8, ptr %s, i32 252
  store volatile i32 0, ptr %p
  %t0 = extractvalue %R %t, 0
  %t1 = extractvalue %R %t, 1
  %t2 = extractvalue %R %t, 2
  %t3 = extractvalue %R %t, 3
  %t4 = extractvalue %R %t, 4
  %t5 = extractvalue %R %t, 5
  %t6 = extractvalue %R %t, 6
  %t7 = extractvalue %R %t, 7
  %t8 = extractvalue %R %t, 8
  %t9 = extractvalue %R %t, 9
  %t10 = extractvalue %R %t, 10
  %t11 = extractvalue %R %t, 11
  %t12 = extractvalue %R %t, 12
  %t13 = extractvalue %R %t, 13
  %t14 = extractvalue %R %t, 14
  %t15 = extractvalue %R %t, 15
  %t16 = extractvalue %R %t, 16
  %t17 = extractvalue %R %t, 17
  %t18 = extractvalue %R %t, 18
  %t19 = extractvalue %R %t, 19
  %t20 = extractvalue %R %t, 20
  %t21 = extractvalue %R %t, 21
  %t22 = extractvalue %R %t, 22
  %t23 = extractvalue %R %t, 23
  %t24 = extractvalue %R %t, 24
  %t25 = extractvalue %R %t, 25
  %t26 = extractvalue %R %t, 26
  %t27 = extractvalue %R %t, 27
  call void asm sideeffect "",
    "r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r"(i32 %t0, i32 %t1,
    i32 %t2, i32 %t3, i32 %t4, i32 %t5, i32 %t6, i32 %t7, i32 %t8, i32 %t9,
    i32 %t10, i32 %t11, i32 %t12, i32 %t13, i32 %t14, i32 %t15, i32 %t16,
    i32 %t17, i32 %t18, i32 %t19, i32 %t20, i32 %t21, i32 %t22, i32 %t23,
    i32 %t24, i32 %t25, i32 %t26, i32 %t27)
  ret void
}

;--- n64.ll
%struct.S = type { [64 x i32] }

declare void @g(ptr)

%R = type {i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
            i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32}

define void @f(i64 %a0, i64 %a1, i64 %a2, i64 %a3, i64 %a4, i64 %a5, i64 %a6,
              i64 %a7, ptr byval(%struct.S) align 8 %s) {
  %buf = alloca [32480 x i8], align 4
  call void @g(ptr %buf)
  %t = call %R asm sideeffect "", "=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r"()
  %p = getelementptr i8, ptr %s, i32 248
  store volatile i32 0, ptr %p
  %t0 = extractvalue %R %t, 0
  %t1 = extractvalue %R %t, 1
  %t2 = extractvalue %R %t, 2
  %t3 = extractvalue %R %t, 3
  %t4 = extractvalue %R %t, 4
  %t5 = extractvalue %R %t, 5
  %t6 = extractvalue %R %t, 6
  %t7 = extractvalue %R %t, 7
  %t8 = extractvalue %R %t, 8
  %t9 = extractvalue %R %t, 9
  %t10 = extractvalue %R %t, 10
  %t11 = extractvalue %R %t, 11
  %t12 = extractvalue %R %t, 12
  %t13 = extractvalue %R %t, 13
  %t14 = extractvalue %R %t, 14
  %t15 = extractvalue %R %t, 15
  %t16 = extractvalue %R %t, 16
  %t17 = extractvalue %R %t, 17
  %t18 = extractvalue %R %t, 18
  %t19 = extractvalue %R %t, 19
  %t20 = extractvalue %R %t, 20
  %t21 = extractvalue %R %t, 21
  %t22 = extractvalue %R %t, 22
  %t23 = extractvalue %R %t, 23
  %t24 = extractvalue %R %t, 24
  %t25 = extractvalue %R %t, 25
  %t26 = extractvalue %R %t, 26
  call void asm sideeffect "",
    "r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r"(i32 %t0, i32 %t1,
    i32 %t2, i32 %t3, i32 %t4, i32 %t5, i32 %t6, i32 %t7, i32 %t8, i32 %t9,
    i32 %t10, i32 %t11, i32 %t12, i32 %t13, i32 %t14, i32 %t15, i32 %t16,
    i32 %t17, i32 %t18, i32 %t19, i32 %t20, i32 %t21, i32 %t22, i32 %t23,
    i32 %t24, i32 %t25, i32 %t26)
  ret void
}

;--- n32.ll
%struct.S = type { [64 x i32] }

declare void @g(ptr)

%R = type {i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
            i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
            i32}

define void @f(i64 %a0, i64 %a1, i64 %a2, i64 %a3, i64 %a4, i64 %a5, i64 %a6,
              i64 %a7, ptr byval(%struct.S) align 8 %s) {
  %buf = alloca [32480 x i8], align 4
  call void @g(ptr %buf)
  %t = call %R asm sideeffect "", "=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r"()
  %p = getelementptr i8, ptr %s, i32 248
  store volatile i32 0, ptr %p
  %t0 = extractvalue %R %t, 0
  %t1 = extractvalue %R %t, 1
  %t2 = extractvalue %R %t, 2
  %t3 = extractvalue %R %t, 3
  %t4 = extractvalue %R %t, 4
  %t5 = extractvalue %R %t, 5
  %t6 = extractvalue %R %t, 6
  %t7 = extractvalue %R %t, 7
  %t8 = extractvalue %R %t, 8
  %t9 = extractvalue %R %t, 9
  %t10 = extractvalue %R %t, 10
  %t11 = extractvalue %R %t, 11
  %t12 = extractvalue %R %t, 12
  %t13 = extractvalue %R %t, 13
  %t14 = extractvalue %R %t, 14
  %t15 = extractvalue %R %t, 15
  %t16 = extractvalue %R %t, 16
  %t17 = extractvalue %R %t, 17
  %t18 = extractvalue %R %t, 18
  %t19 = extractvalue %R %t, 19
  %t20 = extractvalue %R %t, 20
  %t21 = extractvalue %R %t, 21
  %t22 = extractvalue %R %t, 22
  %t23 = extractvalue %R %t, 23
  %t24 = extractvalue %R %t, 24
  %t25 = extractvalue %R %t, 25
  %t26 = extractvalue %R %t, 26
  %t27 = extractvalue %R %t, 27
  call void asm sideeffect "",
    "r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r"(i32 %t0, i32 %t1,
    i32 %t2, i32 %t3, i32 %t4, i32 %t5, i32 %t6, i32 %t7, i32 %t8, i32 %t9,
    i32 %t10, i32 %t11, i32 %t12, i32 %t13, i32 %t14, i32 %t15, i32 %t16,
    i32 %t17, i32 %t18, i32 %t19, i32 %t20, i32 %t21, i32 %t22, i32 %t23,
    i32 %t24, i32 %t25, i32 %t26, i32 %t27)
  ret void
}

;--- msa.ll
%struct.S = type { [64 x i32] }

declare void @g(ptr)

%R = type {i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
            i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32}

define void @f(ptr byval(%struct.S) align 16 %s, ptr %v) {
  %buf = alloca [272 x i8], align 4
  call void @g(ptr %buf)
  %w = load <16 x i8>, ptr %v, align 16
  %t = call %R asm sideeffect "", "=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r"()
  %p = getelementptr i8, ptr %s, i32 240
  store volatile <16 x i8> %w, ptr %p, align 16
  %t0 = extractvalue %R %t, 0
  %t1 = extractvalue %R %t, 1
  %t2 = extractvalue %R %t, 2
  %t3 = extractvalue %R %t, 3
  %t4 = extractvalue %R %t, 4
  %t5 = extractvalue %R %t, 5
  %t6 = extractvalue %R %t, 6
  %t7 = extractvalue %R %t, 7
  %t8 = extractvalue %R %t, 8
  %t9 = extractvalue %R %t, 9
  %t10 = extractvalue %R %t, 10
  %t11 = extractvalue %R %t, 11
  %t12 = extractvalue %R %t, 12
  %t13 = extractvalue %R %t, 13
  %t14 = extractvalue %R %t, 14
  %t15 = extractvalue %R %t, 15
  %t16 = extractvalue %R %t, 16
  %t17 = extractvalue %R %t, 17
  %t18 = extractvalue %R %t, 18
  %t19 = extractvalue %R %t, 19
  %t20 = extractvalue %R %t, 20
  %t21 = extractvalue %R %t, 21
  %t22 = extractvalue %R %t, 22
  %t23 = extractvalue %R %t, 23
  %t24 = extractvalue %R %t, 24
  %t25 = extractvalue %R %t, 25
  %t26 = extractvalue %R %t, 26
  call void asm sideeffect "",
    "r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r"(i32 %t0, i32 %t1,
    i32 %t2, i32 %t3, i32 %t4, i32 %t5, i32 %t6, i32 %t7, i32 %t8, i32 %t9,
    i32 %t10, i32 %t11, i32 %t12, i32 %t13, i32 %t14, i32 %t15, i32 %t16,
    i32 %t17, i32 %t18, i32 %t19, i32 %t20, i32 %t21, i32 %t22, i32 %t23,
    i32 %t24, i32 %t25, i32 %t26)
  ret void
}

;--- n64-split.ll
%struct.S = type { [256 x i32] }

declare void @g(ptr)

%R = type {i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
            i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32}

define void @f(ptr byval(%struct.S) align 8 %s) {
  %buf = alloca [32000 x i8], align 4
  call void @g(ptr %buf)
  %t = call %R asm sideeffect "", "=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r"()
  %p = getelementptr i8, ptr %s, i32 1016
  store volatile i32 0, ptr %p
  %t0 = extractvalue %R %t, 0
  %t1 = extractvalue %R %t, 1
  %t2 = extractvalue %R %t, 2
  %t3 = extractvalue %R %t, 3
  %t4 = extractvalue %R %t, 4
  %t5 = extractvalue %R %t, 5
  %t6 = extractvalue %R %t, 6
  %t7 = extractvalue %R %t, 7
  %t8 = extractvalue %R %t, 8
  %t9 = extractvalue %R %t, 9
  %t10 = extractvalue %R %t, 10
  %t11 = extractvalue %R %t, 11
  %t12 = extractvalue %R %t, 12
  %t13 = extractvalue %R %t, 13
  %t14 = extractvalue %R %t, 14
  %t15 = extractvalue %R %t, 15
  %t16 = extractvalue %R %t, 16
  %t17 = extractvalue %R %t, 17
  %t18 = extractvalue %R %t, 18
  %t19 = extractvalue %R %t, 19
  %t20 = extractvalue %R %t, 20
  %t21 = extractvalue %R %t, 21
  %t22 = extractvalue %R %t, 22
  %t23 = extractvalue %R %t, 23
  %t24 = extractvalue %R %t, 24
  %t25 = extractvalue %R %t, 25
  %t26 = extractvalue %R %t, 26
  call void asm sideeffect "",
    "r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r"(i32 %t0, i32 %t1,
    i32 %t2, i32 %t3, i32 %t4, i32 %t5, i32 %t6, i32 %t7, i32 %t8, i32 %t9,
    i32 %t10, i32 %t11, i32 %t12, i32 %t13, i32 %t14, i32 %t15, i32 %t16,
    i32 %t17, i32 %t18, i32 %t19, i32 %t20, i32 %t21, i32 %t22, i32 %t23,
    i32 %t24, i32 %t25, i32 %t26)
  ret void
}

;--- n32-split.ll
%struct.S = type { [256 x i32] }

declare void @g(ptr)

%R = type {i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
            i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
            i32}

define void @f(ptr byval(%struct.S) align 8 %s) {
  %buf = alloca [32000 x i8], align 4
  call void @g(ptr %buf)
  %t = call %R asm sideeffect "", "=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r"()
  %p = getelementptr i8, ptr %s, i32 1016
  store volatile i32 0, ptr %p
  %t0 = extractvalue %R %t, 0
  %t1 = extractvalue %R %t, 1
  %t2 = extractvalue %R %t, 2
  %t3 = extractvalue %R %t, 3
  %t4 = extractvalue %R %t, 4
  %t5 = extractvalue %R %t, 5
  %t6 = extractvalue %R %t, 6
  %t7 = extractvalue %R %t, 7
  %t8 = extractvalue %R %t, 8
  %t9 = extractvalue %R %t, 9
  %t10 = extractvalue %R %t, 10
  %t11 = extractvalue %R %t, 11
  %t12 = extractvalue %R %t, 12
  %t13 = extractvalue %R %t, 13
  %t14 = extractvalue %R %t, 14
  %t15 = extractvalue %R %t, 15
  %t16 = extractvalue %R %t, 16
  %t17 = extractvalue %R %t, 17
  %t18 = extractvalue %R %t, 18
  %t19 = extractvalue %R %t, 19
  %t20 = extractvalue %R %t, 20
  %t21 = extractvalue %R %t, 21
  %t22 = extractvalue %R %t, 22
  %t23 = extractvalue %R %t, 23
  %t24 = extractvalue %R %t, 24
  %t25 = extractvalue %R %t, 25
  %t26 = extractvalue %R %t, 26
  %t27 = extractvalue %R %t, 27
  call void asm sideeffect "",
    "r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r"(i32 %t0, i32 %t1,
    i32 %t2, i32 %t3, i32 %t4, i32 %t5, i32 %t6, i32 %t7, i32 %t8, i32 %t9,
    i32 %t10, i32 %t11, i32 %t12, i32 %t13, i32 %t14, i32 %t15, i32 %t16,
    i32 %t17, i32 %t18, i32 %t19, i32 %t20, i32 %t21, i32 %t22, i32 %t23,
    i32 %t24, i32 %t25, i32 %t26, i32 %t27)
  ret void
}
