; RUN: llc -mtriple=x86_64-pc-linux -relocation-model=pic %s -filetype=obj -o %t.o
; RUN: %lldb %t.o -b -o "target variable fields.big fields.little fields.native fields.qualified" | FileCheck %s
;
; The fields have the same bytes and underlying Clang type. Only the
; storage order specified by their DWARF base types differs.
; CHECK:      (unsigned short) fields.big = 258{{$}}
; CHECK-NEXT: (unsigned short) fields.little = 513{{$}}
; CHECK-NEXT: (unsigned short) fields.native = 513{{$}}
; CHECK-NEXT: fields.qualified = 258{{$}}

; Self-assignment must preserve the bytes. Also access the field through a
; pointer and have the program check the bytes written by the debugger.
; RUN: %if native && python && system-linux && target-x86_64 && !remote-linux %{ \
; RUN:   %clang_host %t.o -o %t && %lldb %t -b -o "breakpoint set -n main" -o run \
; RUN:     -o "frame variable 'fields.big = fields.big'" \
; RUN:     -o "script f = lldb.target.FindFirstGlobalVariable('fields')" \
; RUN:     -o "script v = f.AddressOf().GetChildMemberWithName('big')" \
; RUN:     -o "script print(v.GetValueAsUnsigned(), v.SetValueFromCString('515'))" \
; RUN:     -o continue | FileCheck %s --check-prefix=WRITE %}
; WRITE: fields.big = fields.big = 258
; WRITE: 258 True
; WRITE: exited with status = 0

; Keep the object away from address zero in the relocatable file.
@pad = global i16 1
@fields = global [8 x i8] c"\01\02\01\02\01\02\01\02", align 2, !dbg !0

define i32 @main() {
  %word = load i16, ptr @fields, align 2
  ; A big-endian store of 515 (0x0203) reads as 0x0302 on x86.
  %ok = icmp eq i16 %word, 770
  %status = select i1 %ok, i32 0, i32 1
  ret i32 %status
}

!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!12}
!0 = !DIGlobalVariableExpression(var: !1, expr: !DIExpression())
!1 = distinct !DIGlobalVariable(name: "fields", scope: !2, file: !3, line: 1, type: !4, isLocal: false, isDefinition: true)
!2 = distinct !DICompileUnit(language: DW_LANG_C11, file: !3, emissionKind: FullDebug, globals: !{!0})
!3 = !DIFile(filename: "fields.c", directory: "/")
!4 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "Fields", file: !3, size: 64, elements: !5)
!5 = !{!6, !7, !8, !13}
!6 = !DIDerivedType(tag: DW_TAG_member, name: "big", scope: !4, baseType: !9, size: 16)
!7 = !DIDerivedType(tag: DW_TAG_member, name: "little", scope: !4, baseType: !10, size: 16, offset: 16)
!8 = !DIDerivedType(tag: DW_TAG_member, name: "native", scope: !4, baseType: !11, size: 16, offset: 32)
!9 = !DIBasicType(name: "unsigned short", size: 16, encoding: DW_ATE_unsigned, flags: DIFlagBigEndian)
!10 = !DIBasicType(name: "unsigned short", size: 16, encoding: DW_ATE_unsigned, flags: DIFlagLittleEndian)
!11 = !DIBasicType(name: "unsigned short", size: 16, encoding: DW_ATE_unsigned)
!12 = !{i32 2, !"Debug Info Version", i32 3}
!13 = !DIDerivedType(tag: DW_TAG_member, name: "qualified", scope: !4, baseType: !14, size: 16, offset: 48)
!14 = !DIDerivedType(tag: DW_TAG_const_type, baseType: !15)
!15 = !DIDerivedType(tag: DW_TAG_typedef, name: "Word", baseType: !9)
