; ThinLTOBitcodeWriter moves some globals to the regular LTO module (M1). If
; such a global has local linkage, it must not stay in @llvm.used or
; @llvm.compiler.used of the ThinLTO module (M0). An entry there is a user of
; the global in M0. Because of this user, the global gets a promoted name
; (<name>.llvm.<module id>), and M0 has an undefined symbol with this name. If
; the global is in a comdat, and the linker selects the comdat of a different
; file, the selected comdat does not define this name.

; The M0 checks and the M1 checks are in the sequence of the output. Thus,
; FileCheck applies --implicit-check-not before the first match, between the
; matches, and after the last match.

; RUN: opt -thinlto-bc -thinlto-split-lto-unit -o %t %s
; RUN: llvm-modextract -b -n 0 -o - %t | llvm-dis | FileCheck --check-prefix=M0 %s \
; RUN:   --implicit-check-not='@rec' --implicit-check-not='@alias_of_vt'
; RUN: llvm-modextract -b -n 1 -o - %t | llvm-dis | FileCheck --check-prefix=M1 %s \
; RUN:   --implicit-check-not='{{@(rec[12]|alias_of_vt)\.llvm\.}}'

target triple = "x86_64-pc-windows-msvc"

$vt = comdat any

;; @vt moves to M1 with all the members of its comdat.
; M0: @vt = external constant [1 x ptr]
; M1: @vt = linkonce_odr constant [1 x ptr] [ptr @vf], comdat, !type
@vt = linkonce_odr constant [1 x ptr] [ptr @vf], comdat, !type !0

;; These members of the comdat have local linkage. Only @llvm.compiler.used and
;; @llvm.used refer to them. M0 has no declaration of them, and M1 has no
;; alias with a promoted name for them.
; M1: @rec1 = private constant ptr @vt, comdat($vt)
@rec1 = private constant ptr @vt, comdat($vt)
; M1: @rec2 = internal constant ptr @vt, comdat($vt)
@rec2 = internal constant ptr @vt, comdat($vt)

;; A function of M0 refers to this local member of the comdat.
;; ThinLTOBitcodeWriter must promote this member, but only M1 has the entry in
;; @llvm.used.
; M0: @used_by_f.llvm.{{[0-9a-f]+}} = external hidden global i32
; M1: @used_by_f = internal global i32 0, comdat($vt)
@used_by_f = internal global i32 0, comdat($vt)

;; @keep stays in M0, and @ext is a declaration. Their entries stay in M0.
; M0: @keep = internal global i8 0
@keep = internal global i8 0
; M0: @ext = external global i8
@ext = external global i8

;; M0 keeps only the entries of @keep, @ext and @vf. M1 has the entries of the
;; definitions that moved, and the entry of @vf.
; M0: @llvm.used = appending global [2 x ptr] [ptr @keep, ptr @ext], section "llvm.metadata"
; M0: @llvm.compiler.used = appending global [1 x ptr] [ptr @vf], section "llvm.metadata"
; M1: @llvm.used = appending global [2 x ptr] [ptr @rec2, ptr @used_by_f], section "llvm.metadata"
; M1: @llvm.compiler.used = appending global [3 x ptr] [ptr @rec1, ptr @alias_of_vt, ptr @vf], section "llvm.metadata"
@llvm.used = appending global [4 x ptr] [ptr @rec2, ptr @used_by_f, ptr @keep, ptr @ext], section "llvm.metadata"
@llvm.compiler.used = appending global [3 x ptr] [ptr @rec1, ptr @alias_of_vt, ptr @vf], section "llvm.metadata"

;; @alias_of_vt is a local alias of a global that moves. Only
;; @llvm.compiler.used refers to this alias.
; M1: @alias_of_vt = internal alias [1 x ptr], ptr @vt
@alias_of_vt = internal alias [1 x ptr], ptr @vt

;; M1 defines the promoted name of @used_by_f as an alias.
; M1: @used_by_f.llvm.{{[0-9a-f]+}} = hidden alias i32, ptr @used_by_f

;; Virtual constant propagation is possible for @vf. M0 keeps the definition,
;; and M1 gets an available_externally copy. The two modules have the entry.
; M0: define i32 @vf(ptr %this)
; M1: define available_externally i32 @vf(ptr %this)
define i32 @vf(ptr %this) readnone {
  ret i32 1
}

; M0: define i32 @f()
define i32 @f() {
  %v = load i32, ptr @used_by_f
  ret i32 %v
}

!0 = !{i64 0, !"typeid"}
