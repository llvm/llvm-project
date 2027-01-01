; RUN: split-file %s %t
; RUN: llvm-link %t/decl.ll %t/def.ll -S -o - | FileCheck %s --check-prefixes=CHECK,DECL-FIRST
; RUN: llvm-link %t/def.ll %t/decl.ll -S -o - | FileCheck %s --check-prefixes=CHECK,DEF-FIRST
; RUN: llvm-link %t/decl.ll %t/noscope.ll -S -o - | FileCheck %s --check-prefix=NOSCOPE
; RUN: llvm-as %t/decl.ll -o %t/decl.bc
; RUN: llvm-as %t/def.ll -o %t/def.bc
; RUN: llvm-as %t/noscope.ll -o %t/noscope.bc
; RUN: llvm-link %t/decl.bc %t/def.bc -S -o - | FileCheck %s --check-prefixes=CHECK,DECL-FIRST
; RUN: llvm-link %t/decl.bc %t/noscope.bc -S -o - | FileCheck %s --check-prefix=NOSCOPE

; When the definition of an ODR-uniqued function-local type completes a forward
; declaration from a previously loaded module, the type must stay in the
; subprogram whose retainedNodes list it.

; CHECK: ![[TYPE:[0-9]+]] = distinct !DICompositeType(tag: DW_TAG_class_type, name: "T", scope: ![[SP:[0-9]+]], identifier: "T")
; CHECK-NOT: !DICompositeType(
; DECL-FIRST: ![[SP]] = distinct !DISubprogram(name: "decl", {{.*}}retainedNodes: ![[NODES:[0-9]+]])
; DEF-FIRST: ![[SP]] = distinct !DISubprogram(name: "def", {{.*}}retainedNodes: ![[NODES:[0-9]+]])
; CHECK: ![[NODES]] = !{![[TYPE]]}
; CHECK-NOT: !DICompositeType(

; The definition may also have no scope and be retained by its compile unit
; instead, which is what clang emits for the object file of a C++20 module.

; NOSCOPE: !DICompileUnit({{.*}}retainedTypes: ![[NODES:[0-9]+]]
; NOSCOPE: ![[NODES]] = !{![[TYPE:[0-9]+]]}
; NOSCOPE: ![[TYPE]] = distinct !DICompositeType(tag: DW_TAG_class_type, name: "T", scope: ![[SP:[0-9]+]], identifier: "T")
; NOSCOPE-NOT: !DICompositeType(
; NOSCOPE: ![[SP]] = distinct !DISubprogram(name: "decl", {{.*}}retainedNodes: ![[NODES]])
; NOSCOPE-NOT: !DICompositeType(

;--- decl.ll
define void @f() !dbg !3 {
  ret void
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "a.cpp", directory: "")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = distinct !DISubprogram(name: "decl", scope: null, spFlags: DISPFlagDefinition, type: !4, unit: !0, retainedNodes: !5)
!4 = !DISubroutineType(types: null)
!5 = !{!6}
!6 = !DICompositeType(tag: DW_TAG_class_type, name: "T", scope: !3, flags: DIFlagFwdDecl, identifier: "T")

;--- def.ll
!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}
!named = !{!6}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "b.cpp", directory: "")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = distinct !DISubprogram(name: "def", scope: null, spFlags: DISPFlagDefinition, type: !4, unit: !0, retainedNodes: !5)
!4 = !DISubroutineType(types: null)
!5 = !{!6}
!6 = !DICompositeType(tag: DW_TAG_class_type, name: "T", scope: !3, identifier: "T")

;--- noscope.ll
!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !1, emissionKind: FullDebug, retainedTypes: !3)
!1 = !DIFile(filename: "b.cpp", directory: "")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{!4}
!4 = !DICompositeType(tag: DW_TAG_class_type, name: "T", identifier: "T")
