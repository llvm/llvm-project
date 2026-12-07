// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefixes=LLVM,LLVMCIR --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefixes=LLVM,OGCG --input-file=%t.ll %s

void f(void);
int g(int *p, int y);
int t(void);
int u(void);

void if_not(int *p) {
  if (!p)
    f();
}

// CIR-LABEL: cir.func{{.*}} @if_not(
// CIR:         %[[B:.*]] = cir.cast ptr_to_bool %{{.*}} : !cir.ptr<!s32i> -> !cir.bool
// CIR-NEXT:    %[[N:.*]] = cir.not %[[B]] : !cir.bool
// CIR-NEXT:    cir.if %[[N]] {
// CIR-NEXT:      cir.call @f()

// LLVM-LABEL: define dso_local void @if_not(
// LLVM:         %[[NONNULL:.*]] = icmp ne ptr %{{.*}}, null
// LLVMCIR-NEXT: %[[LNOT:.*]] = xor i1 %[[NONNULL]], true
// LLVMCIR-NEXT: br i1 %[[LNOT]], label %[[THEN:[a-z0-9.]+]], label %{{[a-z0-9.]+}}
// OGCG-NEXT:    br i1 %[[NONNULL]], label %{{[a-z0-9.]+}}, label %[[THEN:[a-z0-9.]+]]
// LLVM:       {{^}}[[THEN]]:
// LLVM-NEXT:    call void @f()

int not_ternary(int a) { return !a ? t() : u(); }

// CIR-LABEL: cir.func{{.*}} @not_ternary(
// CIR:         %[[B:.*]] = cir.cast int_to_bool %{{.*}} : !s32i -> !cir.bool
// CIR-NEXT:    %{{.*}} = cir.ternary(%[[B]], true {
// CIR-NEXT:      %{{.*}} = cir.call @u()
// CIR:         }, false {
// CIR-NEXT:      %{{.*}} = cir.call @t()

// LLVM-LABEL: define dso_local i32 @not_ternary(
// LLVM:         %[[NONZERO:.*]] = icmp ne i32 %{{.*}}, 0
// LLVM-NEXT:    br i1 %[[NONZERO]], label %[[FALSE:[a-z0-9.]+]], label %[[TRUE:[a-z0-9.]+]]
// LLVMCIR:    {{^}}[[FALSE]]:
// LLVMCIR-NEXT:  %{{.*}} = call i32 @u()
// LLVM:       {{^}}[[TRUE]]:
// LLVM-NEXT:    %{{.*}} = call i32 @t()
// OGCG:       {{^}}[[FALSE]]:
// OGCG-NEXT:    %{{.*}} = call i32 @u()

int not3_ternary(int a) { return !!!a ? t() : u(); }

// CIR-LABEL: cir.func{{.*}} @not3_ternary(
// CIR:         %[[B:.*]] = cir.cast int_to_bool %{{.*}} : !s32i -> !cir.bool
// CIR-NEXT:    %{{.*}} = cir.ternary(%[[B]], true {
// CIR-NEXT:      %{{.*}} = cir.call @u()
// CIR:         }, false {
// CIR-NEXT:      %{{.*}} = cir.call @t()

// LLVM-LABEL: define dso_local i32 @not3_ternary(
// LLVM:         %[[NONZERO:.*]] = icmp ne i32 %{{.*}}, 0
// LLVM-NEXT:    br i1 %[[NONZERO]], label %[[FALSE:[a-z0-9.]+]], label %[[TRUE:[a-z0-9.]+]]
// LLVMCIR:    {{^}}[[FALSE]]:
// LLVMCIR-NEXT:  %{{.*}} = call i32 @u()
// LLVM:       {{^}}[[TRUE]]:
// LLVM-NEXT:    %{{.*}} = call i32 @t()
// OGCG:       {{^}}[[FALSE]]:
// OGCG-NEXT:    %{{.*}} = call i32 @u()

int cmp_ternary(int a, int b) { return !(a == b) ? t() : u(); }

// CIR-LABEL: cir.func{{.*}} @cmp_ternary(
// CIR:         %[[EQ:.*]] = cir.cmp eq %{{.*}}, %{{.*}} : !s32i
// CIR-NEXT:    %{{.*}} = cir.ternary(%[[EQ]], true {
// CIR-NEXT:      %{{.*}} = cir.call @u()
// CIR:         }, false {
// CIR-NEXT:      %{{.*}} = cir.call @t()

// LLVM-LABEL: define dso_local i32 @cmp_ternary(
// LLVM:         %[[EQ:.*]] = icmp eq i32 %{{.*}}, %{{.*}}
// LLVM-NEXT:    br i1 %[[EQ]], label %[[FALSE:[a-z0-9.]+]], label %[[TRUE:[a-z0-9.]+]]
// LLVMCIR:    {{^}}[[FALSE]]:
// LLVMCIR-NEXT:  %{{.*}} = call i32 @u()
// LLVM:       {{^}}[[TRUE]]:
// LLVM-NEXT:    %{{.*}} = call i32 @t()
// OGCG:       {{^}}[[FALSE]]:
// OGCG-NEXT:    %{{.*}} = call i32 @u()

void while_not(volatile int *done) {
  while (!*done)
    f();
}

// CIR-LABEL: cir.func{{.*}} @while_not(
// CIR:         %[[B:.*]] = cir.cast int_to_bool %{{.*}} : !s32i -> !cir.bool
// CIR-NEXT:    %[[N:.*]] = cir.not %[[B]] : !cir.bool
// CIR-NEXT:    cir.condition(%[[N]])

// LLVM-LABEL: define dso_local void @while_not(
// LLVM:         %[[NONZERO:.*]] = icmp ne i32 %{{.*}}, 0
// LLVM-NEXT:    %[[LNOT:.*]] = xor i1 %[[NONZERO]], true
// LLVM-NEXT:    br i1 %[[LNOT]], label %[[BODY:[a-z0-9.]+]], label %{{[a-z0-9.]+}}
// LLVM:       {{^}}[[BODY]]:
// LLVM-NEXT:    call void @f()

int not_or(int *p, int y) {
  if (!p || *p == y)
    return g(p, y);
  return 0;
}

// CIR-LABEL: cir.func{{.*}} @not_or(
// CIR:         %[[B:.*]] = cir.cast ptr_to_bool %{{.*}} : !cir.ptr<!s32i> -> !cir.bool
// CIR-NEXT:    %{{.*}} = cir.ternary(%[[B]], true {
// CIR:           cir.cmp eq
// CIR:         }, false {
// CIR-NEXT:      %{{.+}} = cir.const #true

// LLVM-LABEL: define dso_local i32 @not_or(
// LLVM:         %[[NONNULL:.*]] = icmp ne ptr %{{.*}}, null
// LLVM-NEXT:    br i1 %[[NONNULL]], label %[[RHS:[a-z0-9.]+]], label %[[LHSTRUE:[a-z0-9.]+]]
// LLVM:       {{^}}[[RHS]]:
// LLVM:         %[[CMP:.*]] = icmp eq i32
// LLVMCIR:      %[[OR:.*]] = phi i1 [ true, %[[LHSTRUE]] ], [ %[[CMP]], %[[RHS]] ]
// LLVMCIR:      br i1 %[[OR]], label %[[THEN:[a-z0-9.]+]], label %{{[a-z0-9.]+}}
// OGCG-NEXT:    br i1 %[[CMP]], label %[[THEN:[a-z0-9.]+]], label %{{[a-z0-9.]+}}
// LLVM:       {{^}}[[THEN]]:
// LLVM:         call i32 @g(ptr noundef %{{.+}}, i32 noundef %{{.+}})
