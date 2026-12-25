;; Declarations imported for indirect call promotion get the !kcfi_type of the
;; function's definition, without materializing the definition (the bitcode
;; writer stores !kcfi_type as a module-level attachment). This covers both
;; newly created declarations (@bar) and pre-existing declarations that do not
;; yet carry !kcfi_type (@baz).

; RUN: rm -rf %t && split-file %s %t && cd %t
; RUN: opt -thinlto-bc foo.ll -o foo.o
; RUN: opt -thinlto-bc main.ll -o main.o
; RUN: llvm-lto2 run main.o foo.o -o out -save-temps \
; RUN:   -import-declaration-for-indirect-calls -icp-allow-decls \
; RUN:   -r=foo.o,foo,plx -r=foo.o,baz, -r=main.o,main,plx -r=main.o,foo, \
; RUN:   -r=main.o,bar,pl -r=main.o,baz,pl -r=main.o,fptr,plx -r=main.o,fptr2,plx \
; RUN:   -thinlto-threads=1
; RUN: llvm-dis out.2.3.import.bc -o - | FileCheck %s --check-prefix=IMPORT

; IMPORT-DAG: declare {{.*}}!kcfi_type ![[#BAR_TYPE:]]{{.*}} void @bar()
; IMPORT-DAG: declare {{.*}}!kcfi_type ![[#BAZ_TYPE:]]{{.*}} void @baz()
; IMPORT-DAG: ![[#BAR_TYPE]] = !{i32 12345678}
; IMPORT-DAG: ![[#BAZ_TYPE]] = !{i32 87654321}

;--- foo.ll
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

;; Pre-existing declaration without !kcfi_type should have !kcfi_type attached
;; when imported as a declaration.
declare void @baz()

define void @foo(ptr %fp, ptr %fp2) !prof !15 {
  call void %fp() [ "kcfi"(i32 12345678) ], !prof !0
  call void %fp2() [ "kcfi"(i32 87654321) ], !prof !17
  ret void
}

!0 = !{!"VP", i32 0, i64 10000, i64 -2012135647395072713, i64 10000}
!17 = !{!"VP", i32 0, i64 10000, i64 7546896869197086323, i64 10000}

!llvm.module.flags = !{!1, !16}
!1 = !{i32 1, !"ProfileSummary", !2}
!2 = !{!3, !4, !5, !6, !7, !8, !9, !10}
!3 = !{!"ProfileFormat", !"InstrProf"}
!4 = !{!"TotalCount", i64 10000}
!5 = !{!"MaxCount", i64 10000}
!6 = !{!"MaxInternalCount", i64 10000}
!7 = !{!"MaxFunctionCount", i64 10000}
!8 = !{!"NumCounts", i64 3}
!9 = !{!"NumFunctions", i64 3}
!10 = !{!"DetailedSummary", !11}
!11 = !{!12, !13, !14}
!12 = !{i32 10000, i64 100, i32 1}
!13 = !{i32 990000, i64 100, i32 1}
!14 = !{i32 999999, i64 1, i32 2}
!15 = !{!"function_entry_count", i64 10000}
!16 = !{i32 4, !"kcfi", i32 1}

;--- main.ll
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@fptr = global ptr @bar
@fptr2 = global ptr @baz

define i32 @main() {
  %fp = load ptr, ptr @fptr
  %fp2 = load ptr, ptr @fptr2
  call void @foo(ptr %fp, ptr %fp2)
  ret i32 0
}

declare void @foo(ptr, ptr)

;; The noinline attribute prevents importing bar's and baz's definitions.
define void @bar() #0 !kcfi_type !1 {
  ret void
}

define void @baz() #0 !kcfi_type !2 {
  ret void
}

attributes #0 = { noinline }

!llvm.module.flags = !{!0}
!0 = !{i32 4, !"kcfi", i32 1}
!1 = !{i32 12345678}
!2 = !{i32 87654321}
