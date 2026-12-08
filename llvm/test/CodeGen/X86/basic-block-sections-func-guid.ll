;; Test matching functions with local linkage by their GUIDs (`name:<GUID>`) in
;; the basic block sections profile.
;;
;; @work and @foo have local linkage and @bar has external linkage. The GUID of
;; @work is computed from the source file name and the function name, i.e.,
;; MD5("a.c;work") = 0x776493a8cf165896, as emitted in the BB address map.
; RUN: rm -rf %t && split-file %s %t && cd %t
; RUN: llc < test.ll -mtriple=x86_64 -function-sections -basic-block-address-map \
; RUN:   -basic-block-address-map-emit-func-guid | FileCheck %s --check-prefix=BBADDRMAP
; BBADDRMAP: .quad 8603163541422626966 # function GUID

;; The profiles which must apply specify the single cluster "c 0", which moves
;; the other blocks of the function to its .text.split section. The profile for
;; @work with a different GUID places all blocks in one cluster ("c 0 1 2"),
;; which doesn't create a .text.split section.

;; With function GUIDs, only the profile with the matching GUID applies to
;; @work. Profiles without GUIDs only apply to functions with non-local linkage
;; (@bar), since the profile must specify the GUIDs of all local-linkage
;; functions.
; RUN: llc < test.ll -mtriple=x86_64 -function-sections -basic-block-sections=guids.txt | \
; RUN:   FileCheck %s --check-prefixes=CHECK,GUID
;; With folded aliases (e.g., from ICF) on a single `f` line, only aliases that
;; match in this module receive the profile (here @work and @bar, not @foo
;; despite foo:1234 appearing first).
; RUN: llc < test.ll -mtriple=x86_64 -function-sections -basic-block-sections=aliases.txt | \
; RUN:   FileCheck %s --check-prefixes=CHECK,GUID
;; With a wrong function GUID for @work, its profile does not apply (nor does
;; @foo's, which omits a GUID).
; RUN: llc < test.ll -mtriple=x86_64 -function-sections -basic-block-sections=wrong-guid.txt | \
; RUN:   FileCheck %s --check-prefixes=CHECK,WRONGGUID
;; Without function GUIDs, profiles apply to all functions with the same names.
; RUN: llc < test.ll -mtriple=x86_64 -function-sections -basic-block-sections=no-guids.txt | \
; RUN:   FileCheck %s --check-prefixes=CHECK,NOGUID

; GUID:          .section .text.split.work,"ax",@progbits
; NOGUID:        .section .text.split.work,"ax",@progbits
; WRONGGUID-NOT: .section .text.split.work,"ax",@progbits
; GUID-NOT:      .section .text.split.foo,"ax",@progbits
; WRONGGUID-NOT: .section .text.split.foo,"ax",@progbits
; NOGUID:        .section .text.split.foo,"ax",@progbits
; CHECK:         .section .text.split.bar,"ax",@progbits

;--- guids.txt
v1
f work:1234
c 0 1 2
f work:776493a8cf165896
c 0
f foo
c 0
f bar
c 0
;--- aliases.txt
v1
f foo:1234 work:776493a8cf165896 bar
c 0
;--- wrong-guid.txt
v1
f work:1234
c 0
f foo
c 0
f bar
c 0
;--- no-guids.txt
v1
f work
c 0
f foo
c 0
f bar
c 0
;--- test.ll
source_filename = "a.c"

define internal i32 @work(i32 %x) {
entry:
  %cmp = icmp slt i32 %x, 0
  br i1 %cmp, label %if.then, label %if.else
if.then:
  ret i32 0
if.else:
  ret i32 1
}

define internal i32 @foo(i32 %x) {
entry:
  %cmp = icmp slt i32 %x, 0
  br i1 %cmp, label %if.then, label %if.else
if.then:
  ret i32 0
if.else:
  ret i32 1
}

define i32 @bar(i32 %x) {
entry:
  %cmp = icmp slt i32 %x, 0
  br i1 %cmp, label %if.then, label %if.else
if.then:
  ret i32 0
if.else:
  ret i32 1
}
