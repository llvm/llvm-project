; RUN: not llvm-as %s 2>&1 | FileCheck %s

;; Check verifier doesn't crash with invalid fwd ref scope.

; CHECK: invalid scope
; CHECK: ![[#]] = !DISubprogram(name: "f", linkageName: "f", scope: ![[s:[0-9]+]], type: ![[#]], spFlags: 0)
; CHECK: ![[s]] = !{null}

!named = !{!0}
!0 = !DISubprogram(name: "f", linkageName: "f", scope: !3, type: !2, spFlags: 0)
!2 = !DISubroutineType(types: !3)
!3 = !{null}
