; RUN: rm -rf %t && split-file %s %t
; RUN: opt -O2 %t/x.ll -o %t/x.bc
; RUN: opt -O2 %t/y.ll -o %t/y.bc
; RUN: llvm-link %t/x.bc %t/y.bc -o %t/xy.bc
; RUN: opt -O2 %t/xy.bc | llc -filetype=obj -o %t/xy.o
; RUN: llvm-objdump --no-print-imm-hex --no-show-raw-insn -dr %t/xy.o \
; RUN:   | FileCheck %s
; RUN: opt -passes='lto<O2>' %t/xy.bc | llc -filetype=obj -o %t/lto.o
; RUN: llvm-objdump --no-print-imm-hex --no-show-raw-insn -dr %t/lto.o \
; RUN:   | FileCheck %s
; RUN: opt -passes='thinlto<O2>' %t/xy.bc | llc -filetype=obj -o %t/thinlto.o
; RUN: llvm-objdump --no-print-imm-hex --no-show-raw-insn -dr %t/thinlto.o \
; RUN:   | FileCheck %s
;
; If both modules numbered their __builtin_bpf_passthrough() calls from 0,
; get_b() would be inlined into f() after linking with the same number as the
; call of f(). SimplifyCFG would merge the two calls, and llc would fail with
; "relocation global in PHI node".
;
; Source code:
;   // x.c
;   struct s1 { int a; int b; } __attribute__((preserve_access_index));
;
;   int get_b(void *ctx)
;   {
;           return ((struct s1 *)ctx)->b;
;   }
;   // y.c
;   static long (*bpf_ktime_get_ns)(void) = (void *)5;
;   struct s2 { int c; int d; } __attribute__((preserve_access_index));
;   extern int get_b(void *ctx);
;
;   int f(void *ctx, int c)
;   {
;           int r;
;           if (c) {
;                   bpf_ktime_get_ns();
;                   r = get_b(ctx);
;           } else {
;                   r = ((struct s2 *)ctx)->d;
;           }
;           return r;
;   }
; Compilation flag:
;   clang -target bpf -O2 -g -S -emit-llvm -Xclang -disable-llvm-passes x.c y.c
; The IR is simplified and the debug info is shortened.

; CHECK-LABEL: <f>:
; CHECK:       r1 = 4
; CHECK-NEXT:  CO-RE <byte_off> [[[#]]] struct s1::b (0:1)
; CHECK:       r1 = 4
; CHECK-NEXT:  CO-RE <byte_off> [[[#]]] struct s2::d (0:1)
; CHECK:       w0 = *(u32 *)(r6 + 0)
; CHECK-NEXT:  exit

;--- x.ll
source_filename = "x.c"
target triple = "bpf"

%struct.s1 = type { i32, i32 }

define dso_local i32 @get_b(ptr %ctx) !dbg !4 {
  %b = call ptr @llvm.preserve.struct.access.index.p0.p0(ptr elementtype(%struct.s1) %ctx, i32 1, i32 1), !llvm.preserve.access.index !9
  %v = load i32, ptr %b, align 4
  ret i32 %v
}

declare ptr @llvm.preserve.struct.access.index.p0.p0(ptr, i32 immarg, i32 immarg)

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "x.c", directory: "/tmp")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = distinct !DISubprogram(name: "get_b", scope: !1, file: !1, line: 3, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!5 = !DISubroutineType(types: !6)
!6 = !{!7, !8}
!7 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!8 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
!9 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "s1", file: !1, line: 1, size: 64, elements: !10)
!10 = !{!11, !12}
!11 = !DIDerivedType(tag: DW_TAG_member, name: "a", scope: !9, file: !1, line: 1, baseType: !7, size: 32)
!12 = !DIDerivedType(tag: DW_TAG_member, name: "b", scope: !9, file: !1, line: 1, baseType: !7, size: 32, offset: 32)

;--- y.ll
source_filename = "y.c"
target triple = "bpf"

%struct.s2 = type { i32, i32 }

define dso_local i32 @f(ptr %ctx, i32 %c) !dbg !4 {
entry:
  %tobool = icmp ne i32 %c, 0
  br i1 %tobool, label %if.then, label %if.else

if.then:
  %call = call i64 inttoptr (i64 5 to ptr)()
  %r1 = call i32 @get_b(ptr %ctx), !dbg !13
  br label %if.end

if.else:
  %d = call ptr @llvm.preserve.struct.access.index.p0.p0(ptr elementtype(%struct.s2) %ctx, i32 1, i32 1), !llvm.preserve.access.index !9
  %r2 = load i32, ptr %d, align 4
  br label %if.end

if.end:
  %r = phi i32 [ %r1, %if.then ], [ %r2, %if.else ]
  ret i32 %r
}

declare i32 @get_b(ptr)
declare ptr @llvm.preserve.struct.access.index.p0.p0(ptr, i32 immarg, i32 immarg)

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "y.c", directory: "/tmp")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = distinct !DISubprogram(name: "f", scope: !1, file: !1, line: 5, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!5 = !DISubroutineType(types: !6)
!6 = !{!7, !8, !7}
!7 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!8 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
!9 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "s2", file: !1, line: 2, size: 64, elements: !10)
!10 = !{!11, !12}
!11 = !DIDerivedType(tag: DW_TAG_member, name: "c", scope: !9, file: !1, line: 2, baseType: !7, size: 32)
!12 = !DIDerivedType(tag: DW_TAG_member, name: "d", scope: !9, file: !1, line: 2, baseType: !7, size: 32, offset: 32)
!13 = !DILocation(line: 10, scope: !4)
