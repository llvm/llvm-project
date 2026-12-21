;; Test -unique-section-names-for for explicit custom ELF sections, covering
;; -function-sections, -data-sections, -separate-named-sections,
;; -unique-section-names=false, and -basic-block-sections (all and list modes,
;; with and without -unique-basic-block-section-names, plus cold/EH clusters).

; RUN: split-file %s %t

;; 1. Default (flag unset): custom sections keep their literal names.
; RUN: llc < %t/test.ll -mtriple=x86_64-pc-linux -function-sections -data-sections \
; RUN:   | FileCheck %s --check-prefix=DEFAULT

;; 2. Function/data sections with -unique-section-names-for: listed sections
;;    get unique `<section>.<symbol>` names; unlisted custom sections are unchanged.
; RUN: llc < %t/test.ll -mtriple=x86_64-pc-linux -function-sections -data-sections \
; RUN:   -unique-section-names-for=.sched.text,.spinlock.text,.custom.data \
; RUN:   | FileCheck %s --check-prefix=FNSEC

;; 3. Without -function-sections/-data-sections/-separate-named-sections,
;;    unsplit functions and globals stay in their literal section.
; RUN: llc < %t/test.ll -mtriple=x86_64-pc-linux \
; RUN:   -unique-section-names-for=.sched.text,.custom.data \
; RUN:   | FileCheck %s --check-prefix=DEFAULT

;; 4. With -separate-named-sections, listed sections get unique names (no
;;    redundant `,unique,N`), while unlisted custom sections use `,unique,N`.
; RUN: llc < %t/test.ll -mtriple=x86_64-pc-linux -separate-named-sections \
; RUN:   -unique-section-names-for=.sched.text,.custom.data \
; RUN:   | FileCheck %s --check-prefix=SEP

;; 5. With -unique-section-names=false, listed sections fall back to `,unique,N`
;;    under -function-sections/-data-sections, matching regular .text/.data.
; RUN: llc < %t/test.ll -mtriple=x86_64-pc-linux -function-sections -data-sections \
; RUN:   -unique-section-names=false \
; RUN:   -unique-section-names-for=.sched.text,.custom.data \
; RUN:   | FileCheck %s --check-prefix=NOUNIQUE

;; 6. -basic-block-sections=list with -unique-basic-block-section-names and
;;    -function-sections: entry, numbered cluster, cold, and EH blocks all get
;;    unique names under the custom section prefix.
; RUN: llc < %t/test.ll -mtriple=x86_64-pc-linux -function-sections \
; RUN:   -basic-block-sections=%t/profile.txt -unique-basic-block-section-names \
; RUN:   -unique-section-names-for=.sched.text,.spinlock.text \
; RUN:   | FileCheck %s --check-prefix=BB-UNIQUE

;; 7. -basic-block-sections=list without -unique-basic-block-section-names:
;;    entry, cold, and EH blocks get unique names, while numbered clusters use
;;    `,unique,N` on the function's unique section name (mirroring .text).
; RUN: llc < %t/test.ll -mtriple=x86_64-pc-linux -function-sections \
; RUN:   -basic-block-sections=%t/profile.txt \
; RUN:   -unique-section-names-for=.sched.text,.spinlock.text \
; RUN:   | FileCheck %s --check-prefix=BB-NOUNIQUE

;; 8. -basic-block-sections=list without -function-sections: functions in the
;;    profile get unique names; unprofiled functions stay in the literal section.
; RUN: llc < %t/test.ll -mtriple=x86_64-pc-linux \
; RUN:   -basic-block-sections=%t/profile.txt -unique-basic-block-section-names \
; RUN:   -unique-section-names-for=.sched.text \
; RUN:   | FileCheck %s --check-prefix=BB-NOFNSEC

;; 9. -basic-block-sections=all with -unique-basic-block-section-names:
;;    landing pads are grouped into `<custom>.eh.<fn>` and other blocks get
;;    unique section names.
; RUN: llc < %t/test.ll -mtriple=x86_64-pc-linux \
; RUN:   -basic-block-sections=all -unique-basic-block-section-names \
; RUN:   -unique-section-names-for=.sched.text \
; RUN:   | FileCheck %s --check-prefix=BB-ALL

; DEFAULT: .section .sched.text,"ax",@progbits{{$}}
; DEFAULT-LABEL: sched_hot:
; DEFAULT-NOT: .section .sched.text.
; DEFAULT-LABEL: sched_other:
; DEFAULT: .section .spinlock.text,"ax",@progbits{{$}}
; DEFAULT-LABEL: lock_fn:
; DEFAULT: .section other_section,"ax",@progbits{{$}}
; DEFAULT-LABEL: unlisted_fn:
; DEFAULT: .section .custom.data,"aw",@progbits{{$}}
; DEFAULT-LABEL: custom_var:
; DEFAULT: .section other_data,"aw",@progbits{{$}}
; DEFAULT-LABEL: unlisted_var:

; FNSEC: .section .sched.text.sched_hot,"ax",@progbits{{$}}
; FNSEC-LABEL: sched_hot:
; FNSEC: .section .sched.text.sched_other,"ax",@progbits{{$}}
; FNSEC-LABEL: sched_other:
; FNSEC: .section .spinlock.text.lock_fn,"ax",@progbits{{$}}
; FNSEC-LABEL: lock_fn:
; FNSEC: .section other_section,"ax",@progbits{{$}}
; FNSEC-LABEL: unlisted_fn:
; FNSEC: .section .custom.data.custom_var,"aw",@progbits{{$}}
; FNSEC-LABEL: custom_var:
; FNSEC: .section other_data,"aw",@progbits{{$}}
; FNSEC-LABEL: unlisted_var:

; SEP: .section .sched.text.sched_hot,"ax",@progbits{{$}}
; SEP-LABEL: sched_hot:
; SEP: .section .sched.text.sched_other,"ax",@progbits{{$}}
; SEP-LABEL: sched_other:
; SEP: .section .spinlock.text,"ax",@progbits,unique,{{[0-9]+}}{{$}}
; SEP-LABEL: lock_fn:
; SEP: .section other_section,"ax",@progbits,unique,{{[0-9]+}}{{$}}
; SEP-LABEL: unlisted_fn:
; SEP: .section .custom.data.custom_var,"aw",@progbits{{$}}
; SEP-LABEL: custom_var:
; SEP: .section other_data,"aw",@progbits,unique,{{[0-9]+}}{{$}}
; SEP-LABEL: unlisted_var:

; NOUNIQUE: .section .sched.text,"ax",@progbits,unique,{{[0-9]+}}{{$}}
; NOUNIQUE-LABEL: sched_hot:
; NOUNIQUE: .section .sched.text,"ax",@progbits,unique,{{[0-9]+}}{{$}}
; NOUNIQUE-LABEL: sched_other:
; NOUNIQUE: .section .spinlock.text,"ax",@progbits{{$}}
; NOUNIQUE-LABEL: lock_fn:
; NOUNIQUE: .section other_section,"ax",@progbits{{$}}
; NOUNIQUE-LABEL: unlisted_fn:
; NOUNIQUE: .section .custom.data,"aw",@progbits,unique,{{[0-9]+}}{{$}}
; NOUNIQUE-LABEL: custom_var:
; NOUNIQUE: .section other_data,"aw",@progbits{{$}}
; NOUNIQUE-LABEL: unlisted_var:

; BB-UNIQUE: .section .sched.text.sched_hot,"ax",@progbits{{$}}
; BB-UNIQUE-LABEL: sched_hot:
; BB-UNIQUE: .section .sched.text.sched_hot.sched_hot.__part.1,"ax",@progbits{{$}}
; BB-UNIQUE-LABEL: sched_hot.__part.1:
; BB-UNIQUE: .section .sched.text.split.sched_hot,"ax",@progbits{{$}}
; BB-UNIQUE-LABEL: sched_hot.cold:
; BB-UNIQUE: .section .sched.text.sched_other,"ax",@progbits{{$}}
; BB-UNIQUE-LABEL: sched_other:
; BB-UNIQUE: .section .sched.text.sched_eh,"ax",@progbits{{$}}
; BB-UNIQUE-LABEL: sched_eh:
; BB-UNIQUE: .section .sched.text.eh.sched_eh,"ax",@progbits{{$}}
; BB-UNIQUE-LABEL: sched_eh.eh:
; BB-UNIQUE: .section .spinlock.text.lock_fn,"ax",@progbits{{$}}
; BB-UNIQUE-LABEL: lock_fn:
; BB-UNIQUE: .section other_section,"ax",@progbits,unique,{{[0-9]+}}{{$}}
; BB-UNIQUE-LABEL: unlisted_fn:
; BB-UNIQUE: .section other_section,"ax",@progbits,unique,{{[0-9]+}}{{$}}
; BB-UNIQUE-LABEL: unlisted_fn.cold:

; BB-NOUNIQUE: .section .sched.text.sched_hot,"ax",@progbits{{$}}
; BB-NOUNIQUE-LABEL: sched_hot:
; BB-NOUNIQUE: .section .sched.text.sched_hot,"ax",@progbits,unique,{{[0-9]+}}{{$}}
; BB-NOUNIQUE-LABEL: sched_hot.__part.1:
; BB-NOUNIQUE: .section .sched.text.split.sched_hot,"ax",@progbits{{$}}
; BB-NOUNIQUE-LABEL: sched_hot.cold:
; BB-NOUNIQUE: .section .sched.text.sched_other,"ax",@progbits{{$}}
; BB-NOUNIQUE-LABEL: sched_other:
; BB-NOUNIQUE: .section .sched.text.sched_eh,"ax",@progbits{{$}}
; BB-NOUNIQUE-LABEL: sched_eh:
; BB-NOUNIQUE: .section .sched.text.eh.sched_eh,"ax",@progbits{{$}}
; BB-NOUNIQUE-LABEL: sched_eh.eh:

; BB-NOFNSEC: .section .sched.text.sched_hot,"ax",@progbits{{$}}
; BB-NOFNSEC-LABEL: sched_hot:
; BB-NOFNSEC: .section .sched.text.sched_hot.sched_hot.__part.1,"ax",@progbits{{$}}
; BB-NOFNSEC-LABEL: sched_hot.__part.1:
; BB-NOFNSEC: .section .sched.text.split.sched_hot,"ax",@progbits{{$}}
; BB-NOFNSEC-LABEL: sched_hot.cold:
; BB-NOFNSEC: .section .sched.text,"ax",@progbits{{$}}
; BB-NOFNSEC-LABEL: sched_other:

; BB-ALL: .section .sched.text.sched_hot,"ax",@progbits{{$}}
; BB-ALL-LABEL: sched_hot:
; BB-ALL: .section .sched.text.sched_hot.sched_hot.__part.1,"ax",@progbits{{$}}
; BB-ALL-LABEL: sched_hot.__part.1:
; BB-ALL: .section .sched.text.sched_eh,"ax",@progbits{{$}}
; BB-ALL-LABEL: sched_eh:
; BB-ALL: .section .sched.text.eh.sched_eh,"ax",@progbits{{$}}
; BB-ALL-LABEL: sched_eh.eh:
; BB-ALL: .section other_section,"ax",@progbits,unique,{{[0-9]+}}{{$}}
; BB-ALL-LABEL: unlisted_fn:
; BB-ALL: .section other_section,"ax",@progbits,unique,{{[0-9]+}}{{$}}
; BB-ALL-LABEL: unlisted_fn.__part.1:

;--- profile.txt
v1
f sched_hot
c 0
c 2
f sched_eh
c 0
c 3
f unlisted_fn
c 0

;--- test.ll
@_ZTIi = external constant ptr

declare void @callee1()
declare void @callee2()
declare void @may_throw1()
declare void @may_throw2()
declare i32 @__gxx_personality_v0(...)

define dso_local i32 @sched_hot(i1 zeroext %c) nounwind section ".sched.text" {
entry:
  br i1 %c, label %cold_bb, label %hot_part

cold_bb:
  call void @callee1()
  ret i32 1

hot_part:
  call void @callee2()
  ret i32 2
}

define dso_local i32 @sched_other() nounwind section ".sched.text" {
entry:
  ret i32 0
}

define dso_local void @sched_eh() section ".sched.text" personality ptr @__gxx_personality_v0 {
entry:
  invoke void @may_throw1()
          to label %cont unwind label %lpad1

cont:
  invoke void @may_throw2()
          to label %done unwind label %lpad2

done:
  ret void

lpad1:
  %lp1 = landingpad { ptr, i32 }
          cleanup
          catch ptr @_ZTIi
  resume { ptr, i32 } %lp1

lpad2:
  %lp2 = landingpad { ptr, i32 }
          cleanup
          catch ptr @_ZTIi
  resume { ptr, i32 } %lp2
}

define dso_local i32 @lock_fn() nounwind section ".spinlock.text" {
entry:
  ret i32 0
}

define dso_local i32 @unlisted_fn(i1 zeroext %c) nounwind section "other_section" {
entry:
  br i1 %c, label %cold_bb, label %ret_bb

cold_bb:
  call void @callee1()
  ret i32 1

ret_bb:
  ret i32 0
}

@custom_var = dso_local global i32 1, section ".custom.data", align 4
@unlisted_var = dso_local global i32 2, section "other_data", align 4
