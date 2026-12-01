// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=OGCG --input-file=%t.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fno-assume-sane-operator-new -fclangir -emit-llvm %s -o %t-nosane-cir.ll
// RUN: FileCheck --check-prefix=NOSANE --input-file=%t-nosane-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fno-assume-sane-operator-new -emit-llvm %s -o %t-nosane.ll
// RUN: FileCheck --check-prefix=NOSANE --input-file=%t-nosane.ll %s

void *test_new() { return new int; }

// CIR: cir.call @_Znwm(%{{.*}}) {allocsize = array<i32: 0>, builtin, memory_effects = #cir.memory_effects<other = none, arg_mem = none, other_inaccessible_mem = readwrite, errno_mem = write, target_mem0 = none, target_mem1 = none>} : {{.*}} -> (!cir.ptr<!void> {llvm.noalias{{.*}}})

// LLVM: call noalias noundef nonnull ptr @_Znwm(i64 noundef 4) [[ATTR:#[0-9]+]]
// OGCG: call noalias noundef nonnull ptr @_Znwm(i64 noundef 4) [[ATTR:#[0-9]+]]
// LLVM: attributes [[ATTR]] = { builtin allocsize(0) memory(errnomem: write, other_inaccessiblemem: readwrite) }
// OGCG: attributes [[ATTR]] = { builtin allockind("alloc,uninitialized") allocsize(0) memory(errnomem: write, inaccessiblemem: readwrite) "alloc-family"="_Znwm" }

// NOSANE: call noundef nonnull ptr @_Znwm(i64 noundef 4) [[NOSANE_ATTR:#[0-9]+]]
// NOSANE-NOT: call noalias
// NOSANE: attributes [[NOSANE_ATTR]] = { builtin {{(allockind\("alloc,uninitialized"\) )?}}allocsize(0){{( "alloc-family"="_Znwm")?}} }
// NOSANE-NOT: inaccessiblemem
// NOSANE-NOT: other_inaccessiblemem
