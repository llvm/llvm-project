; A module can request the import of a function by listing its GUID in the
; function_entry_count metadata of one of its functions, which makes the call
; edge critical. With -import-critical-noinline, a noinline callee is imported
; on a critical edge.

; RUN: rm -rf %t && split-file %s %t && cd %t
; RUN: opt -module-summary %p/Inputs/noinline.ll -o noinline.bc

; RUN: opt -module-summary main.ll -o main.bc
; RUN: llvm-lto -thinlto -o main.index main.bc noinline.bc
; RUN: opt -passes=function-import -summary-file main.index.thinlto.bc main.bc -S \
; RUN:   | FileCheck %s --check-prefix=NOIMPORT
; RUN: opt -passes=function-import -import-critical-noinline \
; RUN:   -summary-file main.index.thinlto.bc main.bc -S | FileCheck %s --check-prefix=IMPORT

; Without the GUID in the metadata the edge is not critical, and the noinline
; callee is not imported.
; RUN: sed -e 's/ !prof !0//' main.ll | opt -module-summary -o plain.bc
; RUN: llvm-lto -thinlto -o plain.index plain.bc noinline.bc
; RUN: opt -passes=function-import -import-critical-noinline \
; RUN:   -summary-file plain.index.thinlto.bc plain.bc -S | FileCheck %s --check-prefix=NOIMPORT

; A non-critical edge rejects foo at a higher threshold before the critical
; edge, whose threshold the critical multiplier lowers here, reaches it.
; RUN: opt -module-summary order.ll -o order.bc
; RUN: llvm-lto -thinlto -o order.index order.bc noinline.bc
; RUN: opt -passes=function-import -import-critical-noinline -import-critical-multiplier=0.5 \
; RUN:   -summary-file order.index.thinlto.bc order.bc -S | FileCheck %s --check-prefix=IMPORT

; foo is imported even though nothing in the module calls it.
; RUN: opt -module-summary uncalled.ll -o uncalled.bc
; RUN: llvm-lto -thinlto -o uncalled.index uncalled.bc noinline.bc
; RUN: opt -passes=function-import -import-critical-noinline \
; RUN:   -summary-file uncalled.index.thinlto.bc uncalled.bc -S | FileCheck %s --check-prefix=IMPORT

; NOIMPORT: declare void @foo(ptr)
; IMPORT: define available_externally void @foo

;--- main.ll
define i32 @main() !prof !0 {
  call void @foo(ptr null)
  ret i32 0
}

declare void @foo(ptr)

; 6699318081062747564 is the GUID of foo.
!0 = !{!"function_entry_count", i64 1, i64 6699318081062747564}

;--- order.ll
define void @a() {
  call void @foo(ptr null)
  ret void
}

define void @b() !prof !0 {
  ret void
}

declare void @foo(ptr)

!0 = !{!"function_entry_count", i64 1, i64 6699318081062747564}

;--- uncalled.ll
define void @b() !prof !0 {
  ret void
}

declare void @foo(ptr)

!0 = !{!"function_entry_count", i64 1, i64 6699318081062747564}
