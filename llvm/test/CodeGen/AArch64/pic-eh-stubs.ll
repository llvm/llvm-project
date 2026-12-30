; RUN: llc -mtriple=aarch64-none-linux-gnu -relocation-model=static -o - %s | \
; RUN:   FileCheck %s --check-prefixes=CHECK,UNIQUE
; RUN: llc -mtriple=aarch64-none-linux-gnu -relocation-model=pic -o - %s | \
; RUN:   FileCheck %s --check-prefixes=CHECK,UNIQUE
; RUN: llc -mtriple=aarch64_be-none-linux-gnu -relocation-model=pic -o - %s | \
; RUN:   FileCheck %s --check-prefixes=CHECK,UNIQUE
; RUN: llc -mtriple=aarch64-none-linux-gnu -relocation-model=static \
; RUN:   -unique-section-names=false -o - %s | \
; RUN:   FileCheck %s --check-prefixes=CHECK,NOUNIQUE
; RUN: llc -mtriple=aarch64-none-linux-gnu -relocation-model=pic \
; RUN:   -unique-section-names=false -o - %s | \
; RUN:   FileCheck %s --check-prefixes=CHECK,NOUNIQUE
; RUN: llc -mtriple=aarch64-none-linux-gnu -relocation-model=static \
; RUN:   -unique-section-names=false -filetype=obj -o - %s | \
; RUN:   llvm-readelf -S -g - | \
; RUN:   FileCheck %s --check-prefix=OBJ-NOUNIQUE --implicit-check-not='{{ }}.data{{ }}'

; Make sure exception-handling PIC code can be linked correctly. An alternative
; to the sequence described below would have .gcc_except_table itself writable
; and not use the indirection, but this isn't what LLVM does right now.

  ; There should be a read-only .gcc_except_table section...
; CHECK: .section .gcc_except_table,"a"

  ; ... referring indirectly to stubs for its typeinfo ...
; CHECK: // @TType Encoding = indirect pcrel sdata8
  ; ... one of which is "int"'s typeinfo
; CHECK: [[TYPEINFO_LBL:.Ltmp[0-9]+]]: // TypeInfo 1
; CHECK-NEXT: .xword  .L_ZTIi.DW.stub-[[TYPEINFO_LBL]]

  ; .. and which is properly defined (in a section that the dynamic loader
  ; relocates and that is then read-only) later.
; CHECK: .section .data.rel.ro,"aw",@progbits
; CHECK-NEXT: .p2align 3
; CHECK-NEXT: .L_ZTIi.DW.stub:
; CHECK-NEXT: .xword _ZTIi

; CHECK: .hidden DW.ref.__gxx_personality_v0
; CHECK-NEXT: .weak DW.ref.__gxx_personality_v0
; UNIQUE-NEXT: .section .data.rel.ro.DW.ref.__gxx_personality_v0,"awG",@progbits,DW.ref.__gxx_personality_v0,comdat
; NOUNIQUE-NEXT: .section .data.rel.ro,"awG",@progbits,DW.ref.__gxx_personality_v0,comdat
; CHECK-NEXT: .p2align 3
; CHECK-NEXT: .type DW.ref.__gxx_personality_v0,@object
; CHECK-NEXT: .size DW.ref.__gxx_personality_v0, 8
; CHECK-NEXT: DW.ref.__gxx_personality_v0:
; CHECK-NEXT: .xword __gxx_personality_v0

; CHECK: .hidden DW.ref.__gcc_personality_v0
; CHECK-NEXT: .weak DW.ref.__gcc_personality_v0
; UNIQUE-NEXT: .section .data.rel.ro.DW.ref.__gcc_personality_v0,"awG",@progbits,DW.ref.__gcc_personality_v0,comdat
; NOUNIQUE-NEXT: .section .data.rel.ro,"awG",@progbits,DW.ref.__gcc_personality_v0,comdat
; CHECK-NEXT: .p2align 3
; CHECK-NEXT: .type DW.ref.__gcc_personality_v0,@object
; CHECK-NEXT: .size DW.ref.__gcc_personality_v0, 8
; CHECK-NEXT: DW.ref.__gcc_personality_v0:
; CHECK-NEXT: .xword __gcc_personality_v0

; OBJ-NOUNIQUE: .data.rel.ro PROGBITS {{.*}} WA{{ }}
; OBJ-NOUNIQUE: .data.rel.ro PROGBITS {{.*}} WAG
; OBJ-NOUNIQUE: .data.rel.ro PROGBITS {{.*}} WAG
; OBJ-NOUNIQUE: COMDAT group section [{{.*}}] `.group' [DW.ref.__gxx_personality_v0] contains 2 sections:
; OBJ-NOUNIQUE-NEXT: [Index] Name
; OBJ-NOUNIQUE-NEXT: [{{.*}}] .data.rel.ro
; OBJ-NOUNIQUE-NEXT: [{{.*}}] .rela.data.rel.ro
; OBJ-NOUNIQUE: COMDAT group section [{{.*}}] `.group' [DW.ref.__gcc_personality_v0] contains 2 sections:
; OBJ-NOUNIQUE-NEXT: [Index] Name
; OBJ-NOUNIQUE-NEXT: [{{.*}}] .data.rel.ro
; OBJ-NOUNIQUE-NEXT: [{{.*}}] .rela.data.rel.ro

@_ZTIi = external constant ptr

define i32 @_Z3barv() personality ptr @__gxx_personality_v0 {
entry:
  invoke void @_Z3foov()
          to label %return unwind label %lpad

lpad:                                             ; preds = %entry
  %0 = landingpad { ptr, i32 }
          catch ptr @_ZTIi
  %1 = extractvalue { ptr, i32 } %0, 1
  %2 = tail call i32 @llvm.eh.typeid.for(ptr @_ZTIi) nounwind
  %matches = icmp eq i32 %1, %2
  br i1 %matches, label %catch, label %eh.resume

catch:                                            ; preds = %lpad
  %3 = extractvalue { ptr, i32 } %0, 0
  %4 = tail call ptr @__cxa_begin_catch(ptr %3) nounwind
  %exn.scalar = load i32, ptr %4, align 4
  tail call void @__cxa_end_catch() nounwind
  br label %return

return:                                           ; preds = %entry, %catch
  %retval.0 = phi i32 [ %exn.scalar, %catch ], [ 42, %entry ]
  ret i32 %retval.0

eh.resume:                                        ; preds = %lpad
  resume { ptr, i32 } %0
}

declare void @_Z3foov()

declare i32 @__gxx_personality_v0(...)
declare i32 @__gcc_personality_v0(...)

define void @_Z4bar2v() personality ptr @__gcc_personality_v0 {
entry:
  invoke void @_Z3foov()
          to label %return unwind label %lpad

lpad:
  %0 = landingpad { ptr, i32 }
          cleanup
  call void @_Z3foov() nounwind
  resume { ptr, i32 } %0

return:
  ret void
}

declare i32 @llvm.eh.typeid.for(ptr) nounwind readnone

declare ptr @__cxa_begin_catch(ptr)

declare void @__cxa_end_catch()
