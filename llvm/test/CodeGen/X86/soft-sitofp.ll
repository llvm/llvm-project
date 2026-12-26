; RUN: llc -mtriple=i386-pc-linux < %s | FileCheck %s --check-prefixes=CHECK,X86
; RUN: llc -mtriple=x86_64-pc-linux < %s | FileCheck %s --check-prefixes=CHECK,X64

; Function Attrs: nounwind
; CHECK-LABEL: s64_to_d:
; X86: calll __floatdidf
; X64: jmp __floatdidf
define double @s64_to_d(i64 %n) #0 {
entry:
  %conv = sitofp i64 %n to double
  ret double %conv
}

; CHECK-LABEL: s64_to_f:
; X86: calll __floatdisf
; X64: jmp __floatdisf
define float @s64_to_f(i64 %n) #0 {
entry:
  %conv = sitofp i64 %n to float
  ret float %conv
}

; CHECK-LABEL: s32_to_d:
; CHECK: jmp __floatsidf
define double @s32_to_d(i32 %n) #0 {
entry:
  %conv = sitofp i32 %n to double
  ret double %conv
}

; CHECK-LABEL: s32_to_f:
; CHECK: jmp __floatsisf
define float @s32_to_f(i32 %n) #0 {
entry:
  %conv = sitofp i32 %n to float
  ret float %conv
}

; CHECK-LABEL: u64_to_d:
; X86: calll __floatundidf
; X64: jmp __floatundidf
define double @u64_to_d(i64 %n) #0 {
entry:
  %conv = uitofp i64 %n to double
  ret double %conv
}

; CHECK-LABEL: u64_to_f:
; X86: calll __floatundisf
; X64: jmp __floatundisf
define float @u64_to_f(i64 %n) #0 {
entry:
  %conv = uitofp i64 %n to float
  ret float %conv
}

; CHECK-LABEL: u32_to_d:
; CHECK: jmp __floatunsidf
define double @u32_to_d(i32 %n) #0 {
entry:
  %conv = uitofp i32 %n to double
  ret double %conv
}

; CHECK-LABEL: u32_to_f:
; CHECK: jmp __floatunsisf
define float @u32_to_f(i32 %n) #0 {
entry:
  %conv = uitofp i32 %n to float
  ret float %conv
}

; CHECK-LABEL: d_to_s64:
; X86: calll __fixdfdi
; X64: jmp __fixdfdi
define i64 @d_to_s64(double %n) #0 {
entry:
  %conv = fptosi double %n to i64
  ret i64 %conv
}

; CHECK-LABEL: d_to_s32:
; X86: calll __fixdfsi
; X64: jmp __fixdfsi
define i32 @d_to_s32(double %n) #0 {
entry:
  %conv = fptosi double %n to i32
  ret i32 %conv
}

; CHECK-LABEL: f_to_s64:
; CHECK: jmp __fixsfdi
define i64 @f_to_s64(float %n) #0 {
entry:
  %conv = fptosi float %n to i64
  ret i64 %conv
}

; CHECK-LABEL: f_to_s32:
; CHECK: jmp __fixsfsi
define i32 @f_to_s32(float %n) #0 {
entry:
  %conv = fptosi float %n to i32
  ret i32 %conv
}

; CHECK-LABEL: d_to_u64:
; X86: calll __fixunsdfdi
; X64: jmp __fixunsdfdi
define i64 @d_to_u64(double %n) #0 {
entry:
  %conv = fptoui double %n to i64
  ret i64 %conv
}

; CHECK-LABEL: d_to_u32:
; X86: calll __fixunsdfsi
; X64: jmp __fixunsdfsi
define i32 @d_to_u32(double %n) #0 {
entry:
  %conv = fptoui double %n to i32
  ret i32 %conv
}

; CHECK-LABEL: f_to_u64:
; CHECK: jmp __fixunssfdi
define i64 @f_to_u64(float %n) #0 {
entry:
  %conv = fptoui float %n to i64
  ret i64 %conv
}

; CHECK-LABEL: f_to_u32:
; CHECK: jmp __fixunssfsi
define i32 @f_to_u32(float %n) #0 {
entry:
  %conv = fptoui float %n to i32
  ret i32 %conv
}

; CHECK-LABEL: f_to_s8:
; CHECK: call{{l|q}} __fixsfsi
define i8 @f_to_s8(float %f, i8 %i) #0 {
entry:
  %conv = fptosi float %f to i8
  %add = add i8 %conv, %i
  ret i8 %add
}

; CHECK-LABEL: f_to_u8:
; CHECK: call{{l|q}} __fixunssfsi
define i8 @f_to_u8(float %f, i8 %i) #0 {
entry:
  %conv = fptoui float %f to i8
  %add = add i8 %conv, %i
  ret i8 %add
}

; CHECK-LABEL: f_to_s16:
; CHECK: call{{l|q}} __fixsfsi
define i16 @f_to_s16(float %f, i16 %i) #0 {
entry:
  %conv = fptosi float %f to i16
  %add = add i16 %conv, %i
  ret i16 %add
}

; CHECK-LABEL: f_to_u16:
; CHECK: call{{l|q}} __fixunssfsi
define i16 @f_to_u16(float %f, i16 %i) #0 {
entry:
  %conv = fptoui float %f to i16
  %add = add i16 %conv, %i
  ret i16 %add
}

attributes #0 = { nounwind "use-soft-float"="true" }
