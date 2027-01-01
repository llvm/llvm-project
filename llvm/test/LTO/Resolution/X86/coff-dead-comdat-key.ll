;; LTO does not link a value of a regular LTO module with a summary if the
;; value is dead in the index. If the value is the key of a COMDAT, the IR mover
;; can link other members of the COMDAT. For COFF, a COMDAT that has a member
;; must have a definition of its key. Thus LTO removes the COMDAT from the
;; members. Before the correction, the verifier stopped the link with this
;; message:
;;   COFF comdats must have a defined global value with the same name

; RUN: rm -rf %t && split-file %s %t
; RUN: opt -module-summary %t/a.ll -o %t/a.bc
; RUN: opt -module-summary %t/b.ll -o %t/b.bc
; RUN: llvm-lto2 run %t/a.bc %t/b.bc -o %t/coff -save-temps \
; RUN:   -r %t/a.bc,key,p -r %t/a.bc,f,p -r %t/a.bc,vkey,p -r %t/a.bc,ext,px \
; RUN:   -r %t/a.bc,fn,px -r %t/a.bc,livekey,px -r %t/a.bc,livekey.dead,p \
; RUN:   -r %t/a.bc,live,px \
; RUN:   -r %t/b.bc,key, -r %t/b.bc,dead,p
; RUN: llvm-dis %t/coff.0.0.preopt.bc -o - | FileCheck %s --check-prefix=COFF

;; An ELF group does not use a definition of its key. Thus LTO keeps the COMDAT
;; for ELF.
; RUN: sed 's/x86_64-pc-windows-msvc/x86_64-unknown-linux-gnu/' %t/a.ll > %t/a-elf.ll
; RUN: sed 's/x86_64-pc-windows-msvc/x86_64-unknown-linux-gnu/' %t/b.ll > %t/b-elf.ll
; RUN: opt -module-summary %t/a-elf.ll -o %t/a-elf.bc
; RUN: opt -module-summary %t/b-elf.ll -o %t/b-elf.bc
; RUN: llvm-lto2 run %t/a-elf.bc %t/b-elf.bc -o %t/elf -save-temps \
; RUN:   -r %t/a-elf.bc,key,p -r %t/a-elf.bc,f,p -r %t/a-elf.bc,vkey,p \
; RUN:   -r %t/a-elf.bc,ext,px -r %t/a-elf.bc,fn,px -r %t/a-elf.bc,livekey,px \
; RUN:   -r %t/a-elf.bc,livekey.dead,p -r %t/a-elf.bc,live,px \
; RUN:   -r %t/b-elf.bc,key, -r %t/b-elf.bc,dead,p
; RUN: llvm-dis %t/elf.0.0.preopt.bc -o - | FileCheck %s --check-prefix=ELF

;; The index has no edge for a reference from metadata. Thus a key with local
;; linkage can be dead in the index, and the IR mover links it because a linked
;; value refers to it. LTO must keep the COMDAT, because the combined module has
;; a definition of the key.
; RUN: opt -module-summary %t/c.ll -o %t/c.bc
; RUN: llvm-lto2 run -O0 %t/c.bc -o %t/linked -save-temps -r %t/c.bc,m,px
; RUN: llvm-dis %t/linked.0.0.preopt.bc -o - | FileCheck %s --check-prefix=LINKED

;; Only the COMDAT with a live key stays.
; COFF-NOT:  = comdat
; COFF:      $livekey = comdat any
; COFF-NOT:  = comdat
; COFF:      @vt = internal constant [1 x ptr] zeroinitializer{{(, !guid ![0-9]+)?$}}
; COFF-NEXT: @f.data = private global i32 0{{(, !guid ![0-9]+)?$}}
; COFF-NEXT: @g.data = private global i32 0{{(, !guid ![0-9]+)?$}}
; COFF-NEXT: @ext = constant i32 2{{(, !guid ![0-9]+)?$}}
; COFF-NEXT: @livekey = constant ptr null, comdat{{(, !guid ![0-9]+)?$}}
; COFF-NEXT: @livekey.data = private constant i32 0, comdat($livekey){{(, !guid ![0-9]+)?$}}
; COFF-NEXT: @live = global i8 0
; COFF-NOT:  @key
; COFF-NOT:  @vkey
; COFF-NOT:  define
; COFF:      define void @fn(){{( !guid ![0-9]+)?}} {
; COFF-NOT:  define

; ELF:      @vt = internal constant [1 x ptr] zeroinitializer, comdat($key)
; ELF-NEXT: @f.data = private global i32 0, comdat($f)
; ELF-NEXT: @g.data = private global i32 0, comdat($g)
; ELF-NEXT: @ext = constant i32 2, comdat($vkey)
; ELF-NEXT: @livekey = constant ptr null, comdat{{(, !guid ![0-9]+)?$}}
; ELF-NEXT: @livekey.data = private constant i32 0, comdat($livekey)
; ELF-NEXT: @live = global i8 0
; ELF-NOT:  @key
; ELF-NOT:  @vkey
; ELF-NOT:  define
; ELF:      define void @fn() comdat($vkey)
; ELF-NOT:  define

; LINKED:      $lkey = comdat nodeduplicate
; LINKED:      @lkey = internal global i32 0, comdat{{(, !guid ![0-9]+)?$}}
; LINKED-NEXT: @m = global i32 7, comdat($lkey), !associated ![[#]]

;--- a.ll
;; This is a regular LTO module with a summary. ThinLTOBitcodeWriter writes a
;; module of this type for a split LTO unit.
target triple = "x86_64-pc-windows-msvc"

$key = comdat any
$f = comdat nodeduplicate
$g = comdat nodeduplicate
$vkey = comdat any
$livekey = comdat any

;; The key is an alias, and no value of this module refers to it.
;; ThinLTOBitcodeWriter makes a key of this type if it promotes a variable with
;; local linkage that is the key of a COMDAT.
@vt = internal constant [1 x ptr] zeroinitializer, comdat($key)
@key = hidden alias [1 x ptr], ptr @vt

;; The key is a function, and the other member does not refer to it.
;; SanitizerCoverage makes a COMDAT of this type.
@f.data = private global i32 0, comdat($f)

;; The key has local linkage, and only @f refers to it.
@g.data = private global i32 0, comdat($g)

;; The key is a variable. The other members do not have local linkage, and
;; they are visible to regular objects. The function @fn is one of them.
@vkey = linkonce_odr constant i32 1, comdat
@ext = constant i32 2, comdat($vkey)

;; The key is live, and a different member is dead. The COMDAT must stay.
@livekey = constant ptr null, comdat
@livekey.data = private constant i32 0, comdat($livekey)
@livekey.dead = linkonce_odr constant i32 3, comdat($livekey)

@live = global i8 0

@llvm.compiler.used = appending global [4 x ptr] [ptr @vt, ptr @f.data, ptr @g.data, ptr @livekey.data], section "llvm.metadata"

define void @f() comdat {
  call void @g()
  ret void
}

define internal void @g() comdat {
  ret void
}

define void @fn() comdat($vkey) {
  ret void
}

!llvm.module.flags = !{!0}
!0 = !{i32 1, !"ThinLTO", i32 0}

;--- b.ll
;; This is a ThinLTO module. Only @dead refers to @key, and @dead is dead.
target triple = "x86_64-pc-windows-msvc"

@key = external hidden constant [1 x ptr]

define ptr @dead() {
  ret ptr @key
}

;--- c.ll
;; This is a regular LTO module with a summary.
target triple = "x86_64-pc-windows-msvc"

$lkey = comdat nodeduplicate

;; The key has local linkage, and only the metadata of @m refers to it.
@lkey = internal global i32 0, comdat
@m = global i32 7, comdat($lkey), !associated !1

!llvm.module.flags = !{!0}
!0 = !{i32 1, !"ThinLTO", i32 0}
!1 = !{ptr @lkey}
