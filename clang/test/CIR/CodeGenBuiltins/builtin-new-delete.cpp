// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s


void test_builtins_basic() {
  __builtin_operator_delete(__builtin_operator_new(4));
  // CIR-LABEL: test_builtins_basic
  // CIR: [[P:%.*]] = cir.call @_Znwm({{%.*}}) {allocsize = array<i32: 0>, builtin, memory_effects = #cir.memory_effects<other = none, arg_mem = none, inaccessible_mem = readwrite, errno_mem = write, target_mem0 = none, target_mem1 = none>} : (!u64i {llvm.noundef}) -> (!cir.ptr<!void> {llvm.noalias, llvm.nonnull, llvm.noundef})
  // CIR: cir.call @_ZdlPv([[P]]) {{.*}}builtin{{.*}} : (!cir.ptr<!void> {llvm.allocptr, llvm.noundef}) -> ()
  // CIR: cir.return

  // LLVM-LABEL: test_builtins_basic
  // LLVM: [[P:%.*]] = call noalias noundef nonnull ptr @_Znwm(i64 noundef 4) #[[ATTR_BUILTIN_NEW:.*]]
  // LLVM: call void @_ZdlPv(ptr allocptr noundef [[P]]) #[[ATTR_BUILTIN_DEL:.*]]
  // LLVM: ret void
}

void test_sized_delete() {
  __builtin_operator_delete(__builtin_operator_new(4), 4);

  // CIR-LABEL: test_sized_delete
  // CIR: [[P:%.*]] = cir.call @_Znwm({{%.*}}) {allocsize = array<i32: 0>, builtin, memory_effects = #cir.memory_effects<other = none, arg_mem = none, inaccessible_mem = readwrite, errno_mem = write, target_mem0 = none, target_mem1 = none>} : (!u64i {llvm.noundef}) -> (!cir.ptr<!void> {llvm.noalias, llvm.nonnull, llvm.noundef})
  // CIR: cir.call @_ZdlPvm([[P]], {{%.*}}) {{.*}}builtin{{.*}} : (!cir.ptr<!void> {llvm.allocptr, llvm.noundef}, !u64i {llvm.noundef}) -> ()
  // CIR: cir.return

  // LLVM-LABEL: test_sized_delete
  // LLVM: [[P:%.*]] = call noalias noundef nonnull ptr @_Znwm(i64 noundef 4) #[[ATTR_BUILTIN_NEW]]
  // LLVM: call void @_ZdlPvm(ptr allocptr noundef [[P]], i64 noundef 4) #[[ATTR_BUILTIN_DEL]]
  // LLVM: ret void
}

// LLVM-DAG: attributes #[[ATTR_BUILTIN_NEW]] = {{{.*}}builtin{{.*}}memory(inaccessiblemem: readwrite, errnomem: write){{.*}}}
// LLVM-DAG: attributes #[[ATTR_BUILTIN_DEL]] = {{{.*}}builtin{{.*}}}
