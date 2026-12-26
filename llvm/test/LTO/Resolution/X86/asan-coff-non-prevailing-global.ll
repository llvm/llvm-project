; On COFF, AddressSanitizer makes a registration record (@__asan_global_<name>)
; for each instrumented global variable:
; - The record is in the COMDAT of the global variable.
; - The record refers to the global variable with !associated.
; - @llvm.compiler.used keeps the record.
;
; Make sure that regular LTO can link a module with a non-prevailing copy of
; such a global variable. The record of the non-prevailing copy becomes a
; declaration. This declaration must not keep !associated metadata that refers
; to no global value.
;
; The modules contain only the necessary parts of the output of
; clang -fsanitize=address -flto=full, for a function that returns the string
; literal "hello".
;
; RUN: rm -rf %t && split-file %s %t
; RUN: llvm-as %t/a.ll -o %t/a.bc
; RUN: llvm-as %t/b.ll -o %t/b.bc
;
; The two copies of the string are in regular LTO modules.
; RUN: llvm-lto2 run %t/a.bc %t/b.bc --save-temps -o %t/two \
; RUN:   -r=%t/a.bc,fa,px \
; RUN:   -r='%t/a.bc,??_C@_05CJBACGMB@hello?$AA@,px' \
; RUN:   -r=%t/b.bc,fb,px \
; RUN:   -r='%t/b.bc,??_C@_05CJBACGMB@hello?$AA@,'
; RUN: llvm-dis %t/two.0.0.preopt.bc -o - | FileCheck %s \
; RUN:   --check-prefixes=CHECK,TWO
; RUN: llvm-readobj --sections %t/two.0 | FileCheck %s --check-prefix=OBJ-TWO
; RUN: llvm-nm %t/two.0 | FileCheck %s --check-prefix=SYM \
; RUN:   --implicit-check-not='U {{.*}}__asan_global'
;
; The prevailing copy of the string is in a native object file. Thus,
; regular LTO links only b.bc.
; RUN: llvm-lto2 run %t/b.bc --save-temps -o %t/one \
; RUN:   -r=%t/b.bc,fb,px \
; RUN:   -r='%t/b.bc,??_C@_05CJBACGMB@hello?$AA@,'
; RUN: llvm-dis %t/one.0.0.preopt.bc -o - | FileCheck %s \
; RUN:   --check-prefixes=CHECK,ONE
; RUN: llvm-readobj --sections %t/one.0 | FileCheck %s --check-prefix=OBJ-ONE \
; RUN:   --implicit-check-not='.ASAN$GL'
;
; The record of the prevailing copy stays in the COMDAT of the string.
; TWO-DAG:   @"??_C@_05CJBACGMB@hello?$AA@" = weak_odr dso_local constant { [6 x i8], [26 x i8] } { [6 x i8] c"hello\00", [26 x i8] zeroinitializer }, comdat, align 32
; TWO-DAG:   @"__asan_global_??_C@_05CJBACGMB@hello?$AA@{{(\.[0-9]+)?}}" = private global { i64, i64, i64, i64, i64, i64, i64, i64 } { i64 ptrtoint (ptr @"??_C@_05CJBACGMB@hello?$AA@" to i64), {{.*}} }, section ".ASAN$GL", comdat($"??_C@_05CJBACGMB@hello?$AA@"), align 64, !associated ![[ASSOC:[0-9]+]]
; ONE-DAG:   @"??_C@_05CJBACGMB@hello?$AA@" = available_externally dso_local constant { [6 x i8], [26 x i8] } { [6 x i8] c"hello\00", [26 x i8] zeroinitializer }, align 32
; The record of the non-prevailing copy is a declaration without metadata.
; CHECK-DAG: @"__asan_global_??_C@_05CJBACGMB@hello?$AA@{{(\.[0-9]+)?}}" = external dso_local global { i64, i64, i64, i64, i64, i64, i64, i64 }, section ".ASAN$GL", align 64{{$}}
; TWO:       ![[ASSOC]] = !{ptr @"??_C@_05CJBACGMB@hello?$AA@"}

; There is one record of 64 bytes for the one string that stays.
; OBJ-TWO:      Name: .ASAN$GL
; OBJ-TWO-NEXT: VirtualSize:
; OBJ-TWO-NEXT: VirtualAddress:
; OBJ-TWO-NEXT: RawDataSize: 0x40
; OBJ-TWO-NOT:  Name: .ASAN$GL
; OBJ-ONE:      Name: .text

; SYM: T fa
; SYM: T fb

;--- a.ll
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

$"??_C@_05CJBACGMB@hello?$AA@" = comdat any

@"??_C@_05CJBACGMB@hello?$AA@" = linkonce_odr dso_local constant { [6 x i8], [26 x i8] } { [6 x i8] c"hello\00", [26 x i8] zeroinitializer }, comdat, align 32
@___asan_gen_global = private unnamed_addr constant [8 x i8] c"\22hello\22\00", align 1
@___asan_gen_module = private constant [4 x i8] c"a.c\00", align 1
@"__asan_global_??_C@_05CJBACGMB@hello?$AA@" = private global { i64, i64, i64, i64, i64, i64, i64, i64 } { i64 ptrtoint (ptr @"??_C@_05CJBACGMB@hello?$AA@" to i64), i64 6, i64 32, i64 ptrtoint (ptr @___asan_gen_global to i64), i64 ptrtoint (ptr @___asan_gen_module to i64), i64 0, i64 0, i64 0 }, section ".ASAN$GL", comdat($"??_C@_05CJBACGMB@hello?$AA@"), align 64, !associated !0
@llvm.compiler.used = appending global [2 x ptr] [ptr @"??_C@_05CJBACGMB@hello?$AA@", ptr @"__asan_global_??_C@_05CJBACGMB@hello?$AA@"], section "llvm.metadata"

define dso_local ptr @fa() sanitize_address {
  ret ptr @"??_C@_05CJBACGMB@hello?$AA@"
}

!0 = !{ptr @"??_C@_05CJBACGMB@hello?$AA@"}

;--- b.ll
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

$"??_C@_05CJBACGMB@hello?$AA@" = comdat any

@"??_C@_05CJBACGMB@hello?$AA@" = linkonce_odr dso_local constant { [6 x i8], [26 x i8] } { [6 x i8] c"hello\00", [26 x i8] zeroinitializer }, comdat, align 32
@___asan_gen_global = private unnamed_addr constant [8 x i8] c"\22hello\22\00", align 1
@___asan_gen_module = private constant [4 x i8] c"b.c\00", align 1
@"__asan_global_??_C@_05CJBACGMB@hello?$AA@" = private global { i64, i64, i64, i64, i64, i64, i64, i64 } { i64 ptrtoint (ptr @"??_C@_05CJBACGMB@hello?$AA@" to i64), i64 6, i64 32, i64 ptrtoint (ptr @___asan_gen_global to i64), i64 ptrtoint (ptr @___asan_gen_module to i64), i64 0, i64 0, i64 0 }, section ".ASAN$GL", comdat($"??_C@_05CJBACGMB@hello?$AA@"), align 64, !associated !0
@llvm.compiler.used = appending global [2 x ptr] [ptr @"??_C@_05CJBACGMB@hello?$AA@", ptr @"__asan_global_??_C@_05CJBACGMB@hello?$AA@"], section "llvm.metadata"

define dso_local ptr @fb() sanitize_address {
  ret ptr @"??_C@_05CJBACGMB@hello?$AA@"
}

!0 = !{ptr @"??_C@_05CJBACGMB@hello?$AA@"}
