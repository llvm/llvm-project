// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -verify %s
// RUN: not %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -ast-dump %s \
// RUN:   2>/dev/null | FileCheck %s

// A declare variant whose score or condition has an error is dropped, the
// same as one whose variant has an error.

int h(int); // expected-note 2 {{candidate function not viable}}

void cond_variant(int *p);
// expected-error@+1 {{no matching function for call to 'h'}}
#pragma omp declare variant(cond_variant) match(user = {condition(h(1, 2))})
void cond_base(int *p);

void score_variant(int *p);
// expected-error@+2 {{no matching function for call to 'h'}}
#pragma omp declare variant(score_variant) \
    match(implementation = {vendor(score(h(1, 2)) : llvm)})
void score_base(int *p);

// CHECK: FunctionDecl {{.*}} cond_base
// CHECK-NOT: OMPDeclareVariantAttr
// CHECK: FunctionDecl {{.*}} score_base
// CHECK-NOT: OMPDeclareVariantAttr
// CHECK: FunctionDecl {{.*}} test
void test(int *p) {
  cond_base(p);
  score_base(p);
}
