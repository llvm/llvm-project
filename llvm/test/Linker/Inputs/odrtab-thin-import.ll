target triple = "x86_64-unknown-linux-gnu"

define i32 @callee() {
  ret i32 42
}

!llvm.odrtab = !{!0}
!llvm.odrtab.full = !{!1}
!0 = !{!"source_only", !"source.cc", i32 7, i32 11}
!1 = !{!"source_full", !"source.cc", i32 8, i32 12}
