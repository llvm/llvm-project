// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefix=LLVM

// A `goto *p` inside a nested scope, jumping to a top-level label.
int nested_goto(int x) {
  void *p = &&done;
  if (x)
    goto *p;
done:
  return 0;
}

// CIR-LABEL: cir.func {{.*}} @nested_goto
// CIR:   %[[P:.*]] = cir.alloca "p"
// CIR:   cir.block_address <@nested_goto, "done"> : !cir.ptr<!void>
// CIR:   cir.scope {
// CIR:     cir.if %{{.*}} {
// CIR:       %[[T:.*]] = cir.load align(8) %[[P]]
// CIR:       cir.store %[[T]], %[[ADDR:.*]] : !cir.ptr<!void>, !cir.ptr<!cir.ptr<!void>>
// CIR:     }
// CIR:   }
// CIR:   %[[A:.*]] = cir.load %[[ADDR]] : !cir.ptr<!cir.ptr<!void>>, !cir.ptr<!void>
// CIR:   cir.br ^[[IND:bb[0-9]+]](%[[A]] : !cir.ptr<!void>)
// CIR:   cir.label "done"
// CIR: ^[[IND]](%[[V:[0-9]+]]: !cir.ptr<!void>
// CIR-NEXT: cir.indirect_br %[[V]] : !cir.ptr<!void>, [

// LLVM-LABEL: define dso_local i32 @nested_goto
// LLVM:   store ptr blockaddress(@nested_goto, %[[DONE:.*]]), ptr %{{.*}}, align 8
// LLVM:   indirectbr ptr %{{.*}}, [label %[[DONE]]]

// A top-level `goto *p` whose target label sits inside a nested scope.
int nested_label(int x) {
  void *p;
  if (x) {
  inner:
    return 1;
  }
  p = &&inner;
  goto *p;
}

// The indirect branch goes into the if, the only region holding a label whose
// address is taken; the goto enters the if without evaluating its condition.
// CIR-LABEL: cir.func {{.*}} @nested_label
// CIR:   cir.scope {
// CIR:     cir.if %{{.*}} {
// CIR:       %[[A:.*]] = cir.load %[[ADDR:.*]] : !cir.ptr<!cir.ptr<!void>>, !cir.ptr<!void>
// CIR:       cir.br ^[[IND:bb[0-9]+]](%[[A]] : !cir.ptr<!void>)
// CIR:     ^[[IND]](%[[V:[0-9]+]]: !cir.ptr<!void>
// CIR-NEXT:  cir.indirect_br %[[V]] : !cir.ptr<!void>, [
// CIR:       cir.label "inner"
// CIR:     }
// CIR:   }
// CIR:   cir.block_address <@nested_label, "inner"> : !cir.ptr<!void>
// CIR:   %[[T:.*]] = cir.load align(8)
// CIR:   cir.store %[[T]], %[[ADDR]] : !cir.ptr<!void>, !cir.ptr<!cir.ptr<!void>>

// Both emit the indirectbr block first; the store block branches back up to it.
// LLVM-LABEL: define dso_local i32 @nested_label
// LLVM:   indirectbr ptr %{{.*}}, [label %[[INNER:.*]]]
// LLVM: [[STORE:.*]]:
// LLVM:   store ptr blockaddress(@nested_label, %[[INNER]]), ptr %{{.*}}, align 8
// LLVM:   br label %{{.*}}

// A `goto *p` inside a loop body.
int goto_in_loop(int n) {
  void *p = &&out;
  for (int i = 0; i < n; ++i)
    goto *p;
out:
  return n;
}

// CIR-LABEL: cir.func {{.*}} @goto_in_loop
// CIR:   cir.block_address <@goto_in_loop, "out"> : !cir.ptr<!void>
// CIR:   cir.for : cond {
// CIR:   } body {
// CIR:     %[[T:.*]] = cir.load align(8)
// CIR:     cir.store %[[T]], %{{.*}} : !cir.ptr<!void>, !cir.ptr<!cir.ptr<!void>>
// CIR:   } step {
// CIR:   }
// CIR:   cir.label "out"
// CIR:   cir.indirect_br

// LLVM-LABEL: define dso_local i32 @goto_in_loop
// LLVM:   store ptr blockaddress(@goto_in_loop, %[[OUT:.*]]), ptr %{{.*}}, align 8
// LLVM:   indirectbr ptr %{{.*}}, [label %[[OUT]]]

// An address-taken label as the first statement of the function.
int leading_label(int x) {
first:;
  void *p = &&first;
  if (x)
    goto *p;
  return 0;
}

// CIR-LABEL: cir.func {{.*}} @leading_label
// CIR:   cir.br ^bb1
// CIR: ^bb1:
// CIR:   cir.label "first"
// CIR:   cir.block_address <@leading_label, "first"> : !cir.ptr<!void>
// CIR:   cir.store %{{.*}}, %{{.*}} : !cir.ptr<!void>, !cir.ptr<!cir.ptr<!void>>
// CIR:   cir.indirect_br %{{.*}} : !cir.ptr<!void>, [

// LLVM-LABEL: define dso_local i32 @leading_label
// LLVM:   br label %[[FIRST:.*]]
// LLVM: [[FIRST]]:
// LLVM:   store ptr blockaddress(@leading_label, %[[FIRST]]), ptr %{{.*}}, align 8
// LLVM:   indirectbr ptr %{{.*}}, [label %[[FIRST]]]
