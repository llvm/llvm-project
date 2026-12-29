// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir -verify=cir %s -o -
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm -verify=ogcg %s -o -

struct s {
  int count;
  int array[] __attribute__((counted_by(count)));
};

// A conditional returning a record by value has no addressable base in C.
void test_conditional_base(int cond, struct s *p, struct s *q, int size) {
  // cir-error@+2 {{ClangIR code gen Not Yet Implemented: __builtin_counted_by_ref: unsupported base expression}}
  // ogcg-error@+1 {{cannot compile this __builtin_counted_by_ref base expression yet}}
  *__builtin_counted_by_ref((cond ? *p : *q).array) = size;
}
