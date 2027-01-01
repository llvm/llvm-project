; RUN: opt < %s -passes=asan -asan-use-odr-indicator=0 -asan-use-private-alias=0 -S | FileCheck %s

; Generated like so:
; $ clang -S -emit-llvm -Xclang -disable-llvm-passes -fsanitize=address -O1 t.cpp -o t.ll
; const char *getstr() { return "asdf"; }
; const char *getempty() { return ""; }
; const wchar_t *getwempty() { return L""; }
; extern const char arr[] = "asdf";
; The last three global variables in this file are not from clang. A person
; wrote them manually.

; An instrumented string literal keeps its name and its COMDAT. Thus, the
; linker continues to deduplicate it with other copies of the literal. But the
; literal must not stay in a section with the name ".rdata". lld-link tail
; merges ".rdata" COMDAT sections that have a leader symbol name that starts
; with ??_C@. String tail merging can put an instrumented literal in the
; redzone of a different literal, or put two literals at the same address.
;
; lld-link does not tail merge a section with the name ".rdata$asan", and it
; puts this section in the .rdata section of the image.

; CHECK: $"??_C@_04JIHMPGLA@asdf?$AA@" = comdat any

; CHECK: @"??_C@_04JIHMPGLA@asdf?$AA@" =
; CHECK-SAME: linkonce_odr dso_local constant { [5 x i8], [27 x i8] }
; CHECK-SAME: { [5 x i8] c"asdf\00", [27 x i8] zeroinitializer }, section ".rdata$asan", comdat, align 32

; The empty literals are zeroinitializer, not a ConstantDataSequential. With
; its redzone, each empty literal is 32 zero bytes. Thus, the two empty
; literals have the same contents. Each instrumented literal that is longer
; than 16 bytes also has these 32 zero bytes at its end. Thus, in ".rdata",
; lld-link tail merges the empty literals most easily.
; CHECK: @"??_C@_00CNPNBAHC@?$AA@" =
; CHECK-SAME: linkonce_odr dso_local constant { [1 x i8], [31 x i8] } zeroinitializer, section ".rdata$asan", comdat, align 32

; CHECK: @"??_C@_11LOCGONAA@?$AA?$AA@" =
; CHECK-SAME: linkonce_odr dso_local constant { [1 x i16], [30 x i8] } zeroinitializer, section ".rdata$asan", comdat, align 32

; lld-link does not tail merge a constant that is not a string literal. Such
; a constant stays in its section.
; CHECK: @"?arr@@3QBDB" =
; CHECK-SAME: dso_local constant { [5 x i8], [27 x i8] }
; CHECK-SAME: { [5 x i8] c"asdf\00", [27 x i8] zeroinitializer }, comdat, align 32

; The pass keeps an explicit section.
; CHECK: @"??_C@_03MYSECTION@sec?$AA@" =
; CHECK-SAME: linkonce_odr dso_local constant { [4 x i8], [28 x i8] }
; CHECK-SAME: { [4 x i8] c"sec\00", [28 x i8] zeroinitializer }, section ".mysec", comdat, align 32

; The pass puts only constants in .rdata$asan. A global variable that is not a
; constant must not be in .rdata.
; CHECK: @"??_C@_03WRITABLE@rw?$AA@" =
; CHECK-SAME: linkonce_odr dso_local global { [3 x i8], [29 x i8] }
; CHECK-SAME: { [3 x i8] c"rw\00", [29 x i8] zeroinitializer }, comdat, align 32

; A name with the LLVM mangling escape gives the same symbol in the object
; file. Thus, the pass also puts this literal in .rdata$asan.
; CHECK: @"\01??_C@_03ESCAPED@esc?$AA@" =
; CHECK-SAME: linkonce_odr dso_local constant { [4 x i8], [28 x i8] }
; CHECK-SAME: { [4 x i8] c"esc\00", [28 x i8] zeroinitializer }, section ".rdata$asan", comdat, align 32

; CHECK:      @"__asan_global_??_C@_04JIHMPGLA@asdf?$AA@" =
; CHECK-SAME: private global { i64, i64, i64, i64, i64, i64, i64, i64 }
; CHECK-SAME: { i64 ptrtoint (ptr @"??_C@_04JIHMPGLA@asdf?$AA@" to i64),
; CHECK-SAME:   i64 5, i64 32, i64 ptrtoint (ptr @___asan_gen_global to i64), i64 ptrtoint (ptr @___asan_gen_module to i64), i64 0, i64 0, i64 0 }, section ".ASAN$GL",
; CHECK-SAME:   comdat($"??_C@_04JIHMPGLA@asdf?$AA@"), align 64

; ModuleID = 't.cpp'
source_filename = "t.cpp"
target datalayout = "e-m:w-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc19.13.26131"

$"??_C@_04JIHMPGLA@asdf?$AA@" = comdat any

$"??_C@_00CNPNBAHC@?$AA@" = comdat any

$"??_C@_11LOCGONAA@?$AA?$AA@" = comdat any

$"??_C@_03MYSECTION@sec?$AA@" = comdat any

$"??_C@_03WRITABLE@rw?$AA@" = comdat any

$"\01??_C@_03ESCAPED@esc?$AA@" = comdat any

@"??_C@_04JIHMPGLA@asdf?$AA@" = linkonce_odr dso_local unnamed_addr constant [5 x i8] c"asdf\00", comdat, align 1
@"??_C@_00CNPNBAHC@?$AA@" = linkonce_odr dso_local unnamed_addr constant [1 x i8] zeroinitializer, comdat, align 1
@"??_C@_11LOCGONAA@?$AA?$AA@" = linkonce_odr dso_local unnamed_addr constant [1 x i16] zeroinitializer, comdat, align 2
@"?arr@@3QBDB" = dso_local constant [5 x i8] c"asdf\00", align 1
@"??_C@_03MYSECTION@sec?$AA@" = linkonce_odr dso_local unnamed_addr constant [4 x i8] c"sec\00", section ".mysec", comdat, align 1
@"??_C@_03WRITABLE@rw?$AA@" = linkonce_odr dso_local unnamed_addr global [3 x i8] c"rw\00", comdat, align 1
@"\01??_C@_03ESCAPED@esc?$AA@" = linkonce_odr dso_local unnamed_addr constant [4 x i8] c"esc\00", comdat, align 1

; Function Attrs: nounwind sanitize_address uwtable
define dso_local ptr @"?getstr@@YAPEBDXZ"() #0 {
entry:
  ret ptr @"??_C@_04JIHMPGLA@asdf?$AA@"
}

; Function Attrs: nounwind sanitize_address uwtable
define dso_local ptr @"?getempty@@YAPEBDXZ"() #0 {
entry:
  ret ptr @"??_C@_00CNPNBAHC@?$AA@"
}

; Function Attrs: nounwind sanitize_address uwtable
define dso_local ptr @"?getwempty@@YAPEB_WXZ"() #0 {
entry:
  ret ptr @"??_C@_11LOCGONAA@?$AA?$AA@"
}

attributes #0 = { nounwind sanitize_address uwtable }

!llvm.module.flags = !{!2, !3}
!llvm.ident = !{!4}

!1 = !{!"t.cpp", i32 1, i32 31}
!2 = !{i32 1, !"wchar_size", i32 2}
!3 = !{i32 7, !"PIC Level", i32 2}
!4 = !{!"clang version 7.0.0 "}
