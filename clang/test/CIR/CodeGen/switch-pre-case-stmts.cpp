// RUN: %clang_cc1 -std=c++23 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -std=c++23 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefixes=LLVM,LLVMCIR
// RUN: %clang_cc1 -std=c++23 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefixes=LLVM,OGCG

void pre_case_label() {
  switch (1) {
  LABEL1:;
  case 1:;
  }
}

// CIR-LABEL: cir.func{{.*}} @_Z14pre_case_labelv
// CIR: cir.switch({{.*}} : !s32i) {
// CIR:    cir.br ^bb1
// CIR:  ^bb1:
// CIR:    cir.label "LABEL1"
// CIR:    cir.case(equal, [#cir.int<1> : !s32i]) {
// CIR:      cir.yield loc(#loc7)
// CIR:    }
// CIR:    cir.yield
// CIR:  }

// CIR inserts a bunch of 'empty' blocks all over the place that just jump to
// the next, so unifying these check blocks/checking more is pretty
// awful/doesn't result in good checks.

// LLVM-LABEL: define{{.*}} void @_Z14pre_case_labelv
// LLVM: switch i32 1, label %[[END:.*]] [
// LLVM:    i32 1, label %[[CASE1:.*]]
// LLVM:  ]
// LLVM: [[LABEL:.*]]:{{.*}}; No predecessors!
// LLVM:   br label %[[CASE1]]
// LLVM: [[CASE1]]:
// LLVM:   br label %[[END]]
// LLVM: [[END]]:
// LLVM:   ret void

void multiple_pre_case_labels() {
  switch (1) {
  LABEL1:;
  LABEL2:;
  case 1:;
  }
}

// CIR-LABEL: cir.func{{.*}} @_Z24multiple_pre_case_labelsv
// CIR:  cir.switch({{.*}} : !s32i) {
// CIR:    cir.br ^bb1
// CIR:  ^bb1:
// CIR:    cir.label "LABEL1"
// CIR:    cir.br ^bb2
// CIR:  ^bb2:
// CIR:    cir.label "LABEL2"
// CIR:    cir.case(equal, [#cir.int<1> : !s32i]) {
// CIR:      cir.yield
// CIR:    }
// CIR:    cir.yield
// CIR:  }

// LLVMCIR-LABEL: define{{.*}} @_Z24multiple_pre_case_labelsv
// LLVMCIR:   switch i32 1, label %[[END:.*]] [
// LLVMCIR:     i32 1, label %[[CASE1:.*]]
// LLVMCIR:   ]
// LLVMCIR: [[LABEL1:.*]]:
// LLVMCIR:   br label %[[CASE1]]
// LLVMCIR: [[CASE1]]:
// LLVMCIR:   br label %[[END]]
// LLVMCIR: [[END]]:
// LLVMCIR:   ret void

// OGCG-LABEL: define{{.*}} @_Z24multiple_pre_case_labelsv
// OGCG:   switch i32 1, label %[[END:.*]] [
// OGCG:     i32 1, label %[[CASE1:.*]]
// OGCG:   ]
// OGCG: [[LABEL1:.*]]:{{.*}}; No predecessors!
// OGCG:   br label %[[LABEL2:.*]]
// OGCG: [[LABEL2]]:
// OGCG:   br label %[[CASE1]]
// OGCG: [[CASE1]]:
// OGCG:   br label %[[END]]
// OGCG: [[END]]:
// OGCG:   ret void
// OGCG: }

void pre_case_goto() {
  switch (1) {
    goto end;
    case 1:;
    end:;
  }
}

// CIR-LABEL: cir.func{{.*}} @_Z13pre_case_gotov
// CIR: %[[SLOT:.*]] = cir.alloca "__goto_dest_slot"
// CIR: %[[ONE:.*]] = cir.const #cir.int<1> : !s32i
// CIR: cir.br ^[[PRE_SWITCH:bb[0-9]+]](%[[ONE]] : !s32i)
// CIR: ^[[PRE_SWITCH]](%[[COND:.*]]: !s32i
// CIR-NEXT: cir.switch(%[[COND]] : !s32i) {
// CIR:   %[[END_ID:.*]] = cir.const #cir.int<1> : !s32i
// CIR-NEXT:   cir.store %[[END_ID]], %[[SLOT]]
// CIR-NEXT:   cir.break
// CIR: ^bb1:
// CIR:   cir.case(equal, [#cir.int<1> : !s32i]) {
// CIR:     %[[DEST:.*]] = cir.load %[[SLOT]]
// CIR-NEXT:     cir.switch.flat %[[DEST]] : !s32i, ^[[NORMAL:bb[0-9]+]] [
// CIR-NEXT:       1: ^[[TO_END:bb[0-9]+]]
// CIR:   ^[[TO_END]]:
// CIR:     cir.br ^[[END:bb[0-9]+]]
// CIR:   ^[[NORMAL]]:
// CIR-NEXT:     cir.br ^[[END]]
// CIR:   ^[[END]]:
// CIR-NEXT:     cir.yield
// CIR:   }
// CIR:   cir.yield
// CIR: }
// CIR: %[[DEST2:.*]] = cir.load %[[SLOT]]
// CIR-NEXT: cir.switch.flat %[[DEST2]] : !s32i, ^{{bb[0-9]+}} [
// CIR-NEXT:   1: ^[[ENTER_CASE:bb[0-9]+]]
// CIR: ^[[ENTER_CASE]]:
// CIR-NEXT: %[[CASE_VAL:.*]] = cir.const #cir.int<1> : !s32i
// CIR-NEXT: cir.br ^[[PRE_SWITCH]](%[[CASE_VAL]] : !s32i)

// Both ways into the switch pass the constant 1, so once the goto is folded
// the switch goes away, as in classic codegen.
// LLVMCIR-LABEL: define{{.*}} @_Z13pre_case_gotov
// LLVMCIR-NOT:  switch
// LLVMCIR:      ret void
//
// OGCG-LABEL: define{{.*}} @_Z13pre_case_gotov
// OGCG:  br label %[[END:.*]]
// OGCG: [[END]]:
// OGCG:  ret void

void pre_case_if(int cond) {
  switch (1) {
    if (cond) {}
    case 1:;
  }
}

// CIR-LABEL: cir.func{{.*}} @_Z11pre_case_ifi
// CIR: cir.switch({{.*}} : !s32i) {
// CIR:   cir.scope {
// CIR:     cir.load
// CIR:     cir.cast int_to_bool
// CIR:     cir.if {{.*}} {
// CIR:     }
// CIR:   }
// CIR:   cir.case(equal, [#cir.int<1> : !s32i]) {
// CIR:     cir.yield
// CIR:   }
// CIR:   cir.yield
// CIR: }

// Once again, classic-codegen manages to make this a 'noop' and remove it.
// LLVMCIR-LABEL: define{{.*}} @_Z11pre_case_ifi
// LLVMCIR:  switch i32 1, label %[[END:.*]] [
// LLVMCIR:    i32 1, label %[[CASE1:.*]]
// LLVMCIR:  ]
// LLVMCIR: [[IF_BLOCK:.*]]:{{.*}}; No predecessors!
// LLVMCIR: load i32
// LLVMCIR: icmp ne i32
// LLVMCIR: br i1 %{{.*}}, label %[[TRUE:.*]], label %[[FALSE:.*]]
// LLVMCIR: [[TRUE]]:
// LLVMCIR: br label %[[FALSE]]
// LLVMCIR: [[FALSE]]:
// LLVMCIR: br label %[[CASE1]]
// LLVMCIR: [[CASE1]]:
// LLVMCIR: [[END]]:

// OGCG-LABEL: define{{.*}} @_Z11pre_case_ifi
// OGCG: alloca i32
// OGCG: store i32 %{{.*}}, ptr %
// OGCG: ret void

void pre_case_return() {
  switch (1) {
    return;
    case 1:;
  }
}

// CIR-LABEL: cir.func{{.*}} @_Z15pre_case_returnv
// CIR: cir.switch({{.*}} : !s32i) {
// CIR:   cir.return
// CIR: ^bb1:
// CIR:   cir.case(equal, [#cir.int<1> : !s32i]) {
// CIR:     cir.yield
// CIR:   }
// CIR:   cir.yield
// CIR: }

// Once again, classic codegen skips this entirely, but CIR doesn't.
// LLVMCIR-LABEL: define{{.*}} @_Z15pre_case_returnv
// LLVMCIR: switch i32 1, label %[[END:.*]] [
// LLVMCIR:   i32 1, label %[[CASE1:.*]]
// LLVMCIR: ]
// LLVMCIR: [[ENTRY:.*]]:{{.*}}; No predecessors!
// LLVMCIR:   ret void
// LLVMCIR: [[CASE1]]:
// LLVMCIR: [[END]]:

// OGCG-LABEL: define{{.*}} @_Z15pre_case_returnv
// OGCG: ret void

void pre_case_break() {
  switch (1) {
    break;
    case 1:;
  }
}

// CIR-LABEL: cir.func{{.*}} @_Z14pre_case_breakv
// CIR: cir.switch({{.*}} : !s32i) {
// CIR:   cir.break
// CIR: ^bb1:
// CIR:   cir.case(equal, [#cir.int<1> : !s32i]) {
// CIR:     cir.yield
// CIR:   }
// CIR:   cir.yield
// CIR: }

// LLVMCIR-LABEL: define{{.*}} @_Z14pre_case_breakv
// LLVMCIR: switch i32 1, label %[[END:.*]] [
// LLVMCIR:   i32 1, label %[[CASE1:.*]]
// LLVMCIR: ]
// LLVMCIR: [[ENTRY:.*]]:{{.*}}; No predecessors!
// LLVMCIR: br label %[[END]]
// LLVMCIR: [[CASE1]]:
// LLVMCIR: [[END]]:
//
// OGCG-LABEL: define{{.*}} @_Z14pre_case_breakv
// OGCG: ret void

void label_only_switch() {
  switch (1) {
  LABEL:;
  }
}

// CIR-LABEL: cir.func{{.*}} @_Z17label_only_switchv
// CIR:  cir.switch({{.*}} : !s32i) {
// CIR:    cir.br ^bb1
// CIR:  ^bb1:
// CIR:    cir.label "LABEL"
// CIR:    cir.yield
// CIR:  }
// CIR:}

// LLVM-LABEL: define{{.*}} @_Z17label_only_switchv
// LLVM:   switch i32 1, label %[[END:.*]] [
// LLVM:   ]
// LLVM: [[LABEL:.*]]:{{.*}}; No predecessors!
// LLVM:   br label %[[END]]
// LLVM: [[END]]:
// LLVM:   ret void

void external_goto_into_pre_case(int cond) {
  if (cond) goto LABEL;
  switch (1) {
  LABEL:;
  case 1:;
  }
}
// The label's code moves out of the switch, where the goto reaches it; it enters
// the switch through the case.
// CIR-LABEL: cir.func{{.*}} @_Z27external_goto_into_pre_casei
// CIR: %[[SLOT:.*]] = cir.alloca "__goto_dest_slot"
// CIR: cir.if {{.*}} {
// CIR:   %[[LABEL_ID:.*]] = cir.const #cir.int<[[LABEL:[0-9]+]]> : !s32i
// CIR:   cir.store %[[LABEL_ID]], %[[SLOT]]
// CIR: }
// CIR: cir.scope {
// CIR:   cir.switch.flat %{{.*}} : !s32i, ^[[NORMAL:bb[0-9]+]] [
// CIR-NEXT:  [[LABEL]]: ^[[TO_LABEL:bb[0-9]+]]
// CIR: ^[[TO_LABEL]]:
// CIR:   cir.br ^[[LABEL_BB:bb[0-9]+]]
// CIR: ^[[NORMAL]]:
// CIR:   %[[ONE:.*]] = cir.const #cir.int<1> : !s32i
// CIR:   cir.br ^[[SWITCH_BB:bb[0-9]+]](%[[ONE]] : !s32i)
// CIR: ^[[LABEL_BB]]:
// CIR:   %[[ENTRY_ID:.*]] = cir.const #cir.int<[[CASE_ENTRY:[0-9]+]]> : !s32i
// CIR:   cir.store %[[ENTRY_ID]], %[[SLOT]]
// CIR:   %[[CASE_VAL:.*]] = cir.const #cir.int<1> : !s32i
// CIR:   cir.br ^[[SWITCH_BB]](%[[CASE_VAL]] : !s32i)
// CIR: ^[[SWITCH_BB]](%[[COND:.*]]: !s32i
// CIR-NEXT: cir.switch(%[[COND]] : !s32i) {
// CIR-NEXT:   cir.case(equal, [#cir.int<1> : !s32i]) {
// CIR:     cir.switch.flat %{{.*}} : !s32i, ^{{bb[0-9]+}} [
// CIR-NEXT:  [[CASE_ENTRY]]: ^{{bb[0-9]+}}
// CIR:     cir.yield
// CIR:   }
// CIR:   cir.yield
// CIR: }

// Both ways into the switch pass the constant 1, so the switch folds away.
// LLVMCIR-LABEL: define{{.*}} @_Z27external_goto_into_pre_casei
// LLVMCIR: br i1 %{{.*}}, label %[[TRUE:.*]], label %[[FALSE:.*]]
// LLVMCIR-NOT: switch
// LLVMCIR: [[FALSE]]:
// LLVMCIR:   br label %[[NORMAL:.*]]
// LLVMCIR: [[TRUE]]:
// LLVMCIR:   br label %[[LABEL:.*]]
// LLVMCIR: [[LABEL]]:
// LLVMCIR:   br label %[[CASE1:.*]]
// LLVMCIR: [[NORMAL]]:
// LLVMCIR:   br label %[[CASE1]]
// LLVMCIR: [[CASE1]]:
// LLVMCIR:   ret void

// OGCG-LABEL: define{{.*}} @_Z27external_goto_into_pre_casei
// OGCG: br i1 %{{.*}}, label %[[TRUE:.*]], label %[[FALSE:.*]]
// OGCG: [[TRUE]]:
// OGCG:   br label %[[LABEL:.*]]
// OGCG: [[FALSE]]:
// OGCG: switch i32 1, label %[[END:.*]] [
// OGCG:   i32 1, label %[[CASE1:.*]]
// OGCG: ]
// OGCG: [[LABEL]]:
// OGCG:   br label %[[CASE1]]
// OGCG: [[CASE1]]:
// OGCG:   br label %[[END]]
// OGCG: [[END]]:
// OGCG:   ret void

void external_goto_into_pre_case_empty(int cond) {
  if (cond) goto LABEL;
  switch (1) {
  LABEL:;
  }
}
// The label's code moves out of the switch and leaves it through the switch
// exit; the switch, now empty, folds away.
// CIR-LABEL: cir.func{{.*}} @_Z33external_goto_into_pre_case_emptyi
// CIR: %[[SLOT:.*]] = cir.alloca "__goto_dest_slot"
// CIR: cir.if {{.*}} {
// CIR:   %[[LABEL_ID:.*]] = cir.const #cir.int<[[LABEL:[0-9]+]]> : !s32i
// CIR:   cir.store %[[LABEL_ID]], %[[SLOT]]
// CIR: }
// CIR: cir.scope {
// CIR:   cir.switch.flat %{{.*}} : !s32i, ^[[NORMAL:bb[0-9]+]] [
// CIR-NEXT:  [[LABEL]]: ^[[TO_LABEL:bb[0-9]+]]
// CIR: ^[[TO_LABEL]]:
// CIR:   cir.br ^[[LABEL_BB:bb[0-9]+]]
// CIR: ^[[NORMAL]]:
// CIR:   cir.br ^[[EXIT:bb[0-9]+]]
// CIR: ^[[LABEL_BB]]:
// CIR:   cir.br ^[[EXIT]]
// CIR: ^[[EXIT]]:
// CIR:   cir.yield
// CIR-NOT: cir.switch(

// LLVMCIR-LABEL: define{{.*}} @_Z33external_goto_into_pre_case_emptyi
// LLVMCIR: br i1 %{{.*}}, label %[[TRUE:.*]], label %[[FALSE:.*]]
// LLVMCIR-NOT: switch
// LLVMCIR: [[FALSE]]:
// LLVMCIR:   br label %[[END:.*]]
// LLVMCIR: [[TRUE]]:
// LLVMCIR:   br label %[[END]]
// LLVMCIR: [[END]]:

// OGCG-LABEL: define{{.*}} @_Z33external_goto_into_pre_case_emptyi
// OGCG: br i1 %{{.*}}, label %[[TRUE:.*]], label %[[FALSE:.*]]
// OGCG: [[TRUE]]:
// OGCG:   br label %[[LABEL:.*]]
// OGCG: [[FALSE]]:
// OGCG: switch i32 1, label %[[END:.*]] [
// OGCG: ]
// OGCG: [[LABEL]]:
// OGCG:   br label %[[END]]
// OGCG: [[END]]:
// OGCG:   ret void
