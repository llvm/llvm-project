// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefix=OGCG

int shouldNotGenBranchRet(int x) {
  if (x > 5)
    goto err;
  return 0;
err:
  return -1;
}
// CIR:  cir.func {{.*}} @_Z21shouldNotGenBranchReti
// CIR:    [[SLOT:%.*]] = cir.alloca "__goto_dest_slot"
// CIR:    cir.scope {
// CIR:      cir.if {{.*}} {
// CIR:        [[ID:%.*]] = cir.const #cir.int<1> : !s32i
// CIR:        cir.store [[ID]], [[SLOT]] : !s32i, !cir.ptr<!s32i>
// CIR:      }
// CIR:      [[DEST:%.*]] = cir.load [[SLOT]] : !cir.ptr<!s32i>, !s32i
// CIR:      cir.switch.flat [[DEST]] : !s32i, ^[[SCOPE_EXIT:bb[0-9]+]] [
// CIR-NEXT:   1: ^[[LEAVE_SCOPE:bb[0-9]+]]
// CIR-NEXT: ]
// CIR:    ^[[LEAVE_SCOPE]]:
// CIR-NEXT: cir.br ^[[SCOPE_EXIT]]
// CIR:    ^[[SCOPE_EXIT]]:
// CIR-NEXT: cir.yield
// CIR:    }
// CIR:    [[DEST:%.*]] = cir.load [[SLOT]] : !cir.ptr<!s32i>, !s32i
// CIR:    cir.switch.flat [[DEST]] : !s32i, ^[[CONT:bb[0-9]+]] [
// CIR-NEXT: 1: ^[[ERR:bb[0-9]+]]
// CIR-NEXT: ]
// CIR:  ^[[ERR]]:
// CIR-NOT:  cir.label
// CIR:    [[ZERO:%.*]] = cir.const #cir.int<0> : !s32i
// CIR-NEXT:    cir.store [[ZERO]], [[SLOT]] : !s32i, !cir.ptr<!s32i>
// CIR:    [[MINUS_ONE:%.*]] = cir.const #cir.int<-1> : !s32i
// CIR:    cir.store [[MINUS_ONE]], [[RETVAL:%.*]] : !s32i, !cir.ptr<!s32i>
// CIR:    [[RET:%.*]] = cir.load [[RETVAL]] : !cir.ptr<!s32i>, !s32i
// CIR:    cir.return [[RET]] : !s32i
// CIR:  ^[[CONT]]:
// CIR:    [[ZERO:%.*]] = cir.const #cir.int<0> : !s32i
// CIR:    cir.store [[ZERO]], [[RETVAL]] : !s32i, !cir.ptr<!s32i>
// CIR:    [[RET:%.*]] = cir.load [[RETVAL]] : !cir.ptr<!s32i>, !s32i
// CIR:    cir.return [[RET]] : !s32i

// LLVM: define dso_local noundef i32 @_Z21shouldNotGenBranchReti
// LLVM:   [[COND:%.*]] = load i32, ptr {{.*}}, align 4
// LLVM:   [[CMP:%.*]] = icmp sgt i32 [[COND]], 5
// LLVM:   br i1 [[CMP]], label %[[ERR:.*]], label %[[CONT:.*]]
// LLVM: [[ERR]]:
// LLVM:   store i32 -1, ptr %[[RETVAL:.*]], align 4
// LLVM:   [[RET:%.*]] = load i32, ptr %[[RETVAL]], align 4
// LLVM:   ret i32 [[RET]]
// LLVM: [[CONT]]:
// LLVM:   store i32 0, ptr %[[RETVAL]], align 4
// LLVM:   [[RET:%.*]] = load i32, ptr %[[RETVAL]], align 4
// LLVM:   ret i32 [[RET]]

// OGCG: define dso_local noundef i32 @_Z21shouldNotGenBranchReti
// OGCG: if.then:
// OGCG:   br label %err
// OGCG: if.end:
// OGCG:   br label %return
// OGCG: err:
// OGCG:   br label %return
// OGCG: return:

int shouldGenBranch(int x) {
  if (x > 5)
    goto err;
  x++;
err:
  return -1;
}
// CIR:  cir.func {{.*}} @_Z15shouldGenBranchi
// CIR:    [[SLOT:%.*]] = cir.alloca "__goto_dest_slot"
// CIR:    cir.if {{.*}} {
// CIR:      [[ID:%.*]] = cir.const #cir.int<1> : !s32i
// CIR:      cir.store [[ID]], [[SLOT]] : !s32i, !cir.ptr<!s32i>
// CIR:    }
// CIR:      cir.yield
// CIR-NEXT: }
// CIR-NEXT: [[DEST:%.*]] = cir.load [[SLOT]] : !cir.ptr<!s32i>, !s32i
// CIR-NEXT: cir.switch.flat [[DEST]] : !s32i, ^[[CONT:bb[0-9]+]] [
// CIR-NEXT:   1: ^[[GOTO:bb[0-9]+]]
// CIR-NEXT: ]
// CIR:  ^[[GOTO]]:
// CIR:    cir.br ^[[ERR:bb[0-9]+]]
// CIR:  ^[[CONT]]:
// CIR:    cir.inc nsw
// CIR:    cir.br ^[[ERR]]
// CIR:  ^[[ERR]]:
// CIR-NOT:  cir.label
// CIR:    cir.const #cir.int<-1>

// LLVM: define dso_local noundef i32 @_Z15shouldGenBranchi
// LLVM:   br i1 [[CMP:%.*]], label %[[GOTO:.*]], label %[[CONT:.*]]
// LLVM: [[GOTO]]:
// LLVM:   br label %[[ERR:.*]]
// LLVM: [[CONT]]:
// LLVM:   add nsw i32 {{.*}}, 1
// LLVM:   br label %[[ERR]]
// LLVM: [[ERR]]:
// LLVM:   ret i32 -1

// OGCG: define dso_local noundef i32 @_Z15shouldGenBranchi
// OGCG: if.then:
// OGCG:   br label %err
// OGCG: if.end:
// OGCG:   br label %err
// OGCG: err:
// OGCG:   ret

void severalLabelsInARow(int a) {
  int b = a;
  goto end1;
  b = b + 1;
  goto end2;
end1:
end2:
  b = b + 2;
}
// CIR:  cir.func {{.*}} @_Z19severalLabelsInARowi
// CIR:    cir.br ^[[END:bb[0-9]+]]
// CIR:  ^bb{{[0-9]+}}:  // no predecessors
// CIR:    cir.br ^[[END]]
// CIR:  ^[[END]]:
// CIR-NOT:  cir.label
// CIR:    cir.add nsw

// LLVM: define dso_local void @_Z19severalLabelsInARowi
// LLVM:   br label %[[END:.*]]
// LLVM: [[UNRE:.*]]:                                                ; No predecessors!
// LLVM:   br label %[[END]]
// LLVM: [[END]]:
// LLVM:   ret

// OGCG: define dso_local void @_Z19severalLabelsInARowi
// OGCG:   br label %end1
// OGCG: end1:
// OGCG:   br label %end2
// OGCG: end2:
// OGCG:   ret

void severalGotosInARow(int a) {
  int b = a;
  goto end;
  goto end;
end:
  b = b + 2;
}
// CIR:  cir.func {{.*}} @_Z18severalGotosInARowi
// CIR:    cir.br ^[[END:bb[0-9]+]]
// CIR:  ^bb{{[0-9]+}}:  // no predecessors
// CIR-NEXT:    cir.br ^[[END]]
// CIR:  ^[[END]]:
// CIR-NEXT:    cir.load

// LLVM: define dso_local void @_Z18severalGotosInARowi
// LLVM:   br label %[[END:.*]]
// LLVM: [[UNRE:.*]]:                                                ; No predecessors!
// LLVM:   br label %[[END]]
// LLVM: [[END]]:
// LLVM:   ret void

// OGCG: define dso_local void @_Z18severalGotosInARowi(i32 noundef %a) #0 {
// OGCG:   br label %end
// OGCG: end:
// OGCG:   ret void

extern "C" void action1();
extern "C" void action2();
extern "C" void multiple_non_case(int v) {
  switch (v) {
    default:
        action1();
      l2:
        action2();
        break;
  }
}

// CIR: cir.func {{.*}} @multiple_non_case
// CIR: cir.switch
// CIR: cir.case(default, []) {
// CIR: cir.call @action1()
// CIR: cir.br ^[[BB1:[a-zA-Z0-9]+]]
// CIR: ^[[BB1]]:
// CIR: cir.label
// CIR: cir.call @action2()
// CIR: cir.break

// LLVM: define dso_local void @multiple_non_case
// LLVM: [[SWDEFAULT:.*]]:
// LLVM:   call void @action1()
// LLVM:   br label %[[L2:.*]]
// LLVM: [[L2]]:
// LLVM:   call void @action2()
// LLVM:   br label %[[BREAK:.*]]

// OGCG: define dso_local void @multiple_non_case
// OGCG: sw.default:
// OGCG:   call void @action1()
// OGCG:   br label %l2
// OGCG: l2:
// OGCG:   call void @action2()
// OGCG:   br label [[BREAK:%.*]]

extern "C" void case_follow_label(int v) {
  switch (v) {
    case 1:
    label:
    case 2:
      action1();
      break;
    default:
      action2();
      goto label;
  }
}

// CIR: cir.func {{.*}} @case_follow_label
// CIR: %[[SLOT:.*]] = cir.alloca "__goto_dest_slot"
// CIR: cir.br ^[[PRE_SWITCH:bb[0-9]+]](%{{.+}} : !s32i)
// CIR: ^[[PRE_SWITCH]](%[[COND:.*]]: !s32i
// CIR-NEXT: cir.switch(%[[COND]] : !s32i)
// CIR: cir.case(equal, [#cir.int<1> : !s32i]) {
// CIR:   %[[DEST:.*]] = cir.load %[[SLOT]]
// CIR-NEXT:   cir.switch.flat %[[DEST]] : !s32i, ^[[NORMAL:bb[0-9]+]] [
// CIR-NEXT:     [[LABEL_ID:[0-9]+]]: ^[[TO_LABEL:bb[0-9]+]],
// CIR-NEXT:     [[CASE2:[0-9]+]]: ^[[TO_CASE2:bb[0-9]+]]
// CIR: ^[[TO_LABEL]]:
// CIR:   cir.br ^[[LABEL:bb[0-9]+]]
// CIR: ^[[TO_CASE2]]:
// CIR:   cir.br ^[[CASE2_BODY:bb[0-9]+]]
// CIR: ^[[NORMAL]]:
// CIR-NEXT:   cir.br ^[[LABEL]]
// CIR: ^[[LABEL]]:
// CIR-NEXT:   cir.br ^[[CASE2_BODY]]
// CIR: ^[[CASE2_BODY]]:
// CIR-NEXT:   cir.scope {
// CIR-NEXT:     cir.call @action1()
// CIR-NEXT:   }
// CIR-NEXT:   cir.break
// CIR: cir.case(default, []) {
// CIR:   cir.call @action2()
// CIR-NEXT:   %[[ID:.*]] = cir.const #cir.int<[[LABEL_ID]]> : !s32i
// CIR-NEXT:   cir.store %[[ID]], %[[SLOT]]
// CIR-NEXT:   cir.break
// CIR: cir.break
// CIR-NEXT: ^{{bb[0-9]+}}:
// CIR-NEXT: cir.case(equal, [#cir.int<2> : !s32i]) {
// CIR-NEXT:   %[[CASE2_ID:.*]] = cir.const #cir.int<[[CASE2]]> : !s32i
// CIR-NEXT:   cir.store %[[CASE2_ID]], %[[SLOT]]
// CIR-NEXT:   cir.break
// CIR: cir.switch.flat %{{.+}} : !s32i, ^{{bb[0-9]+}} [
// CIR-NEXT:   [[LABEL_ID]]: ^[[ENTER_CASE1_A:bb[0-9]+]],
// CIR-NEXT:   [[CASE2]]: ^[[ENTER_CASE1_B:bb[0-9]+]]
// CIR: ^[[ENTER_CASE1_A]]:
// CIR-NEXT: %[[CASE1_VAL_A:.*]] = cir.const #cir.int<1> : !s32i
// CIR-NEXT: cir.br ^[[PRE_SWITCH]](%[[CASE1_VAL_A]] : !s32i)
// CIR: ^[[ENTER_CASE1_B]]:
// CIR-NEXT: %[[CASE1_VAL_B:.*]] = cir.const #cir.int<1> : !s32i
// CIR-NEXT: cir.br ^[[PRE_SWITCH]](%[[CASE1_VAL_B]] : !s32i)

// LLVM: define dso_local void @case_follow_label
// LLVM:  switch i32 %{{.*}}, label %[[SWDEFAULT:.*]] [
// LLVM:    i32 1, label %[[CASE1:.*]]
// LLVM:    i32 2, label %[[CASE2:.*]]
// LLVM:  ]
// LLVM: [[TO_LABEL:[0-9]+]]:
// LLVM:   br label %[[LABEL:.*]]
// LLVM: [[TO_CASE2:[0-9]+]]:
// LLVM:   br label %[[CASE2_BODY:.*]]
// LLVM: [[CASE1]]:
// LLVM:   br label %[[LABEL]]
// LLVM: [[LABEL]]:
// LLVM:   br label %[[CASE2_BODY]]
// LLVM: [[CASE2_BODY]]:
// LLVM:   call void @action1()
// LLVM:   br label %[[BREAK:.*]]
// LLVM: [[SWDEFAULT]]:
// LLVM:   call void @action2()
// LLVM:   br label %[[GOTO:.*]]
// LLVM: [[GOTO]]:
// LLVM:   br label %[[TO_LABEL]]
// LLVM: [[CASE2]]:
// LLVM:   br label %[[TO_CASE2]]
// LLVM: [[BREAK]]:
// LLVM:   ret void

// OGCG: define dso_local void @case_follow_label
// OGCG: sw.bb:
// OGCG:   br label %label
// OGCG: label:
// OGCG:   br label %sw.bb1
// OGCG: sw.bb1:
// OGCG:   call void @action1()
// OGCG:   br label %sw.epilog
// OGCG: sw.default:
// OGCG:   call void @action2()
// OGCG:   br label %label
// OGCG: sw.epilog:
// OGCG:   ret void

extern "C" void default_follow_label(int v) {
  switch (v) {
    case 1:
    case 2:
      action1();
      break;
    label:
    default:
      action2();
      goto label;
  }
}

// CIR: cir.func {{.*}} @default_follow_label
// CIR: %[[SLOT:.*]] = cir.alloca "__goto_dest_slot"
// CIR: cir.br ^[[PRE_SWITCH:bb[0-9]+]](%{{.+}} : !s32i)
// CIR: ^[[PRE_SWITCH]](%[[COND:.*]]: !s32i
// CIR-NEXT: cir.switch(%[[COND]] : !s32i)
// CIR: cir.case(equal, [#cir.int<1> : !s32i]) {
// CIR:   cir.yield
// CIR: cir.case(equal, [#cir.int<2> : !s32i]) {
// CIR:   cir.switch.flat %{{.+}} : !s32i, ^[[NORMAL:bb[0-9]+]] [
// CIR-NEXT:     [[DEFAULT:[0-9]+]]: ^[[TO_DEFAULT:bb[0-9]+]]
// CIR: ^[[TO_DEFAULT]]:
// CIR:   cir.br ^[[LABEL:bb[0-9]+]]
// CIR: ^[[NORMAL]]:
// CIR:   cir.call @action1()
// CIR:   cir.break
// CIR: ^[[LABEL]]:
// CIR-NEXT: cir.scope {
// CIR-NEXT:   cir.call @action2()
// CIR-NEXT: }
// CIR-NEXT: cir.br ^[[LABEL]]
// CIR: cir.break
// CIR-NEXT: ^{{bb[0-9]+}}:
// CIR-NEXT: cir.case(default, []) {
// CIR-NEXT:   %[[DEFAULT_ID:.*]] = cir.const #cir.int<[[DEFAULT]]> : !s32i
// CIR-NEXT:   cir.store %[[DEFAULT_ID]], %[[SLOT]]
// CIR-NEXT:   cir.break
// CIR: cir.switch.flat %{{.+}} : !s32i, ^{{bb[0-9]+}} [
// CIR-NEXT:   [[DEFAULT]]: ^[[ENTER_CASE2:bb[0-9]+]]
// CIR: ^[[ENTER_CASE2]]:
// CIR-NEXT: %[[CASE2_VAL:.*]] = cir.const #cir.int<2> : !s32i
// CIR-NEXT: cir.br ^[[PRE_SWITCH]](%[[CASE2_VAL]] : !s32i)

// LLVM: define dso_local void @default_follow_label
// LLVM:  switch i32 {{.*}}, label %[[SWDEFAULT:.*]] [
// LLVM:    i32 1, label %[[CASE2:.*]]
// LLVM:    i32 2, label %[[CASE2]]
// LLVM:  ]
// LLVM: [[TO_LABEL:[0-9]+]]:
// LLVM:   br label %[[LABEL:.*]]
// LLVM: [[CASE2]]:
// LLVM:   call void @action1()
// LLVM:   br label %[[RET:.*]]
// LLVM: [[LABEL]]:
// LLVM:   call void @action2()
// LLVM:   br label %[[GOTO:.*]]
// LLVM: [[GOTO]]:
// LLVM:   br label %[[LABEL]]
// LLVM: [[SWDEFAULT]]:
// LLVM:   br label %[[TO_LABEL]]
// LLVM: [[RET]]:
// LLVM:   ret void

// OGCG: define dso_local void @default_follow_label
// OGCG: sw.bb:
// OGCG:   call void @action1()
// OGCG:   br label %sw.epilog
// OGCG: label:
// OGCG:   br label %sw.default
// OGCG: sw.default:
// OGCG:   call void @action2()
// OGCG:   br label %label
// OGCG: sw.epilog:
// OGCG:   ret void

void g3() {
label:
  goto label;
}

// CIR:  cir.func {{.*}} @_Z2g3v
// CIR:    cir.br ^[[LABEL:bb[0-9]+]]
// CIR:  ^[[LABEL]]:
// CIR-NEXT:    cir.br ^[[LABEL]]

// LLVM: define dso_local void @_Z2g3v()
// LLVM:   br label %1
// LLVM: 1:
// LLVM:   br label %1

// OGCG: define dso_local void @_Z2g3v()
// OGCG:   br label %label
// OGCG: label:
// OGCG:   br label %label

// A goto into a while loop keeps the loop's hints on its back edge.
extern "C" void goto_into_while(int n) {
  if (n > 5)
    goto inside;
#pragma clang loop unroll_count(4)
  while (n--) {
    action1();
  inside:
    action2();
  }
}

// CIR: cir.func {{.*}} @goto_into_while
// CIR:   cir.while {
// CIR:   } do {
// CIR:   } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_count = 4>

// LLVM: define dso_local void @goto_into_while
// LLVM:   br i1 %{{.*}}, label %[[GOTO:.*]], label %[[NORMAL:.*]]
// LLVM: [[NORMAL]]:
// LLVM:   br label %[[COND:.*]]
// LLVM: [[GOTO]]:
// LLVM:   br label %[[TO_INSIDE:.*]]
// LLVM: [[COND]]:
// LLVM:   br i1 %{{.*}}, label %[[BODY:.*]], label %[[END:.*]]
// LLVM: [[TO_INSIDE]]:
// LLVM:   br label %[[INSIDE:.*]]
// LLVM: [[BODY]]:
// LLVM:   call void @action1()
// LLVM:   br label %[[INSIDE]]
// LLVM: [[INSIDE]]:
// LLVM:   call void @action2()
// LLVM:   br label %[[BACK_EDGE:.*]]
// LLVM: [[BACK_EDGE]]:
// LLVM:   br label %[[COND]], !llvm.loop [[LOOP:![0-9]+]]
// LLVM: [[END]]:
// LLVM:   ret void

// OGCG: define dso_local void @goto_into_while
// OGCG:   br i1 %cmp, label %if.then, label %if.end
// OGCG: if.then:
// OGCG:   br label %inside
// OGCG: if.end:
// OGCG:   br label %while.cond
// OGCG: while.cond:
// OGCG:   br i1 %tobool, label %while.body, label %while.end
// OGCG: while.body:
// OGCG:   call void @action1()
// OGCG:   br label %inside
// OGCG: inside:
// OGCG:   call void @action2()
// OGCG:   br label %while.cond, !llvm.loop [[LOOP:![0-9]+]]
// OGCG: while.end:
// OGCG:   ret void

// LLVM: [[LOOP]] = distinct !{[[LOOP]], [[MP:![0-9]+]], [[UNROLL:![0-9]+]]}
// LLVM: [[MP]] = !{!"llvm.loop.mustprogress"}
// LLVM: [[UNROLL]] = !{!"llvm.loop.unroll.count", i32 4}

// OGCG: [[LOOP]] = distinct !{[[LOOP]], [[MP:![0-9]+]], [[UNROLL:![0-9]+]]}
// OGCG: [[MP]] = !{!"llvm.loop.mustprogress"}
// OGCG: [[UNROLL]] = !{!"llvm.loop.unroll.count", i32 4}
