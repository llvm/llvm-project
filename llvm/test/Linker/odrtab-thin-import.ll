; RUN: opt -module-summary %s -o %t.bc
; RUN: opt -module-summary %p/Inputs/odrtab-thin-import.ll -o %t.src.bc
; RUN: llvm-lto -thinlto -o %t.index %t.bc %t.src.bc
; RUN: opt -passes=function-import -summary-file %t.index.thinlto.bc %t.bc -S \
; RUN:   | FileCheck %s

; ThinLTO imports @callee but must not append the source module's complete
; llvm.odrtab to the destination module. The destination's own table remains.
; CHECK: define available_externally i32 @callee()
; CHECK: !llvm.odrtab = !{![[DEST:[0-9]+]]}
; CHECK: !llvm.odrtab.full = !{![[FULL:[0-9]+]]}
; CHECK-NOT: source_only
; CHECK: ![[DEST]] = !{!"destination_only", !"destination.cc", i32 3, i32 5}
; CHECK: ![[FULL]] = !{!"destination_full", !"destination.cc", i32 4, i32 6}

target triple = "x86_64-unknown-linux-gnu"

define i32 @main() {
  %value = call i32 @callee()
  ret i32 %value
}

declare i32 @callee()

!llvm.odrtab = !{!0}
!llvm.odrtab.full = !{!1}
!0 = !{!"destination_only", !"destination.cc", i32 3, i32 5}
!1 = !{!"destination_full", !"destination.cc", i32 4, i32 6}
