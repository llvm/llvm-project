; RUN: opt -O2 %s | llc -filetype=obj -o %t
; RUN: llvm-objdump --no-print-imm-hex --no-show-raw-insn -dr %t | FileCheck %s
;
; A store through a pointer may alias a CO-RE relocation global, so GVN does
; not move the load of the global, and each access keeps the offset folded
; into its load insn. An offset added to ctx instead would be rejected by
; older kernels when ctx is PTR_TO_CTX.
;
; Source code:
;   static long (*bpf_ktime_get_ns)(void) = (void *)5;
;   struct t { long a; long b; } __attribute__((preserve_access_index));
;
;   long f(struct t *ctx, long *out, int c)
;   {
;           if (c) {
;                   bpf_ktime_get_ns();
;                   *out = ctx->b;
;           }
;           return ctx->b;
;   }
; Compilation flag:
;   clang -target bpf -O2 -g -S -emit-llvm -Xclang -disable-llvm-passes t.c
; The IR is simplified and the debug info is shortened.

; CHECK-LABEL: <f>:
; CHECK-NOT:   {{r[0-9]+ \+= r[0-9]+}}
; CHECK:       r{{[0-9]+}} = *(u64 *)(r{{[0-9]+}} + 8)
; CHECK-NEXT:  CO-RE <byte_off> [[[#]]] struct t::b (0:1)
; CHECK-NOT:   {{r[0-9]+ \+= r[0-9]+}}
; CHECK:       r0 = *(u64 *)(r{{[0-9]+}} + 8)
; CHECK-NEXT:  CO-RE <byte_off> [[[#]]] struct t::b (0:1)
; CHECK-NEXT:  exit

target triple = "bpf"

%struct.t = type { i64, i64 }

define dso_local i64 @f(ptr %ctx, ptr %out, i32 %c) !dbg !4 {
entry:
  %tobool = icmp ne i32 %c, 0
  br i1 %tobool, label %if.then, label %if.end

if.then:
  %call = call i64 inttoptr (i64 5 to ptr)()
  %b1 = call ptr @llvm.preserve.struct.access.index.p0.p0(ptr elementtype(%struct.t) %ctx, i32 1, i32 1), !llvm.preserve.access.index !9
  %v1 = load i64, ptr %b1, align 8
  store i64 %v1, ptr %out, align 8
  br label %if.end

if.end:
  %b2 = call ptr @llvm.preserve.struct.access.index.p0.p0(ptr elementtype(%struct.t) %ctx, i32 1, i32 1), !llvm.preserve.access.index !9
  %v2 = load i64, ptr %b2, align 8
  ret i64 %v2
}

declare ptr @llvm.preserve.struct.access.index.p0.p0(ptr, i32 immarg, i32 immarg)

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "t.c", directory: "/tmp")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = distinct !DISubprogram(name: "f", scope: !1, file: !1, line: 4, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!5 = !DISubroutineType(types: !6)
!6 = !{!7, !8, !13, !14}
!7 = !DIBasicType(name: "long", size: 64, encoding: DW_ATE_signed)
!8 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !9, size: 64)
!9 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "t", file: !1, line: 2, size: 128, elements: !10)
!10 = !{!11, !12}
!11 = !DIDerivedType(tag: DW_TAG_member, name: "a", scope: !9, file: !1, line: 2, baseType: !7, size: 64)
!12 = !DIDerivedType(tag: DW_TAG_member, name: "b", scope: !9, file: !1, line: 2, baseType: !7, size: 64, offset: 64)
!13 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !7, size: 64)
!14 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
