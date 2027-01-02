;; The ThinLTO backend changes a value that is dead in the index into a
;; declaration. If the value is the key of a COMDAT, a live member can stay in
;; the COMDAT. For COFF, a COMDAT that has a member must have a definition of
;; its key. Thus the backend removes the COMDAT from the members. Before the
;; correction, the verifier stopped the link with this message:
;;   COFF comdats must have a defined global value with the same name

; RUN: rm -rf %t && split-file %s %t
; RUN: opt -module-summary %t/a.ll -o %t/a.bc
;; The promote file has the module before internalization. Internalization can
;; also remove a COMDAT.
; RUN: llvm-lto2 run %t/a.bc -o %t/coff -save-temps \
; RUN:   -r %t/a.bc,key,p -r %t/a.bc,f,p -r %t/a.bc,vkey,p -r %t/a.bc,ext,px \
; RUN:   -r %t/a.bc,fn,px -r %t/a.bc,akey,p -r %t/a.bc,avt,p -r %t/a.bc,aext,px \
; RUN:   -r %t/a.bc,livekey,px -r %t/a.bc,livekey.dead,p -r %t/a.bc,live,px
; RUN: llvm-dis %t/coff.1.1.promote.bc -o - | FileCheck %s --check-prefix=COFF

;; An ELF group does not use a definition of its key. Thus the backend keeps
;; the COMDAT for ELF.
; RUN: sed 's/x86_64-pc-windows-msvc/x86_64-unknown-linux-gnu/' %t/a.ll > %t/a-elf.ll
; RUN: opt -module-summary %t/a-elf.ll -o %t/a-elf.bc
; RUN: llvm-lto2 run %t/a-elf.bc -o %t/elf -save-temps \
; RUN:   -r %t/a-elf.bc,key,p -r %t/a-elf.bc,f,p -r %t/a-elf.bc,vkey,p \
; RUN:   -r %t/a-elf.bc,ext,px -r %t/a-elf.bc,fn,px -r %t/a-elf.bc,akey,p \
; RUN:   -r %t/a-elf.bc,avt,p -r %t/a-elf.bc,aext,px -r %t/a-elf.bc,livekey,px \
; RUN:   -r %t/a-elf.bc,livekey.dead,p -r %t/a-elf.bc,live,px
; RUN: llvm-dis %t/elf.1.1.promote.bc -o - | FileCheck %s --check-prefix=ELF

;; Only the COMDAT with a live key stays.
; COFF-NOT:  = comdat
; COFF:      $livekey = comdat any
; COFF-NOT:  = comdat
; COFF:      @vt = internal constant [1 x ptr] zeroinitializer{{(, !guid ![0-9]+)?$}}
; COFF-NEXT: @rec = private constant ptr @vt{{(, !guid ![0-9]+)?$}}
; COFF-NEXT: @f.guard = private global i32 0{{(, !guid ![0-9]+)?$}}
; COFF-NEXT: @f.counter = private global i8 0{{(, !guid ![0-9]+)?$}}
; COFF-NEXT: @g.guard = private global i32 0{{(, !guid ![0-9]+)?$}}
; COFF-NEXT: @g.counter = private global i8 0{{(, !guid ![0-9]+)?$}}
; COFF-NEXT: @ext = constant i32 2{{(, !guid ![0-9]+)?$}}
; COFF:      @aext = constant i32 3{{(, !guid ![0-9]+)?$}}
; COFF-NEXT: @livekey = constant ptr null, comdat{{(, !guid ![0-9]+)?$}}
; COFF-NEXT: @livekey.data = private constant i32 0, comdat($livekey){{(, !guid ![0-9]+)?$}}
; COFF-NEXT: @live = global i8 0
; COFF-NOT:  alias
; COFF-NOT:  @vkey
; COFF-NOT:  define
; COFF:      define void @fn(){{( !guid ![0-9]+)?}} {
; COFF-NOT:  define

; ELF:      @vt = internal constant [1 x ptr] zeroinitializer, comdat($key)
; ELF-NEXT: @rec = private constant ptr @vt, comdat($key)
; ELF-NEXT: @f.guard = private global i32 0, comdat($f)
; ELF-NEXT: @f.counter = private global i8 0, comdat($f)
; ELF-NEXT: @g.guard = private global i32 0, comdat($g)
; ELF-NEXT: @g.counter = private global i8 0, comdat($g)
; ELF-NEXT: @ext = constant i32 2, comdat($vkey)
; ELF:      @aext = constant i32 3, comdat($akey)
; ELF-NEXT: @livekey = constant ptr null, comdat{{(, !guid ![0-9]+)?$}}
; ELF-NEXT: @livekey.data = private constant i32 0, comdat($livekey)
; ELF-NEXT: @live = global i8 0
; ELF-NOT:  alias
; ELF-NOT:  @vkey
; ELF-NOT:  define
; ELF:      define void @fn() comdat($vkey)
; ELF-NOT:  define

;--- a.ll
;; This is a ThinLTO module.
target triple = "x86_64-pc-windows-msvc"

$key = comdat any
$f = comdat nodeduplicate
$g = comdat nodeduplicate
$vkey = comdat any
$akey = comdat any
$livekey = comdat any

;; The key is an alias, and no value of this module refers to it.
@vt = internal constant [1 x ptr] zeroinitializer, comdat($key)
@rec = private constant ptr @vt, comdat($key)
@key = hidden alias [1 x ptr], ptr @vt

;; The key is a function, and the other members do not refer to it.
;; SanitizerCoverage makes a COMDAT of this type.
@f.guard = private global i32 0, comdat($f)
@f.counter = private global i8 0, comdat($f)

;; The key has local linkage, and only @f refers to it.
@g.guard = private global i32 0, comdat($g)
@g.counter = private global i8 0, comdat($g)

;; The key is a variable. The other members do not have local linkage, and
;; they are visible to regular objects. The function @fn is one of them.
@vkey = linkonce_odr constant i32 1, comdat
@ext = constant i32 2, comdat($vkey)

;; The key is an alias, and its aliasee is dead. The other member does not refer
;; to the aliasee.
@avt = linkonce_odr constant [1 x ptr] zeroinitializer, comdat($akey)
@aext = constant i32 3, comdat($akey)
@akey = alias [1 x ptr], ptr @avt

;; The key is live, and a different member is dead. The COMDAT must stay.
@livekey = constant ptr null, comdat
@livekey.data = private constant i32 0, comdat($livekey)
@livekey.dead = linkonce_odr constant i32 3, comdat($livekey)

@live = global i8 0

@llvm.compiler.used = appending global [7 x ptr] [ptr @vt, ptr @rec, ptr @f.guard, ptr @f.counter, ptr @g.guard, ptr @g.counter, ptr @livekey.data], section "llvm.metadata"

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
