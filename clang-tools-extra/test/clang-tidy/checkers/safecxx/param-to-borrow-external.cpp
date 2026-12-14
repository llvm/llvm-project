// RUN: %check_clang_tidy -std=c++20-or-later %s safecxx-param-to-borrow %t -- \
// RUN:   -config="{CheckOptions: {safecxx-param-to-borrow.RewriteExternalFunctions: true}}"

#feature on safety

struct Fp { int f; };

void get_power(int exponent, Fp* power, int* found);
// CHECK-FIXES: void get_power(int exponent, Fp^ power, int^ found);

void get_power(int exponent, Fp* power, int* found) {
  // CHECK-MESSAGES: :[[@LINE-1]]:34: warning: parameter 'power' can be the borrow 'Fp^' [safecxx-param-to-borrow]
  // CHECK-MESSAGES: :[[@LINE-2]]:46: warning: parameter 'found' can be the borrow 'int^' [safecxx-param-to-borrow]
  // CHECK-FIXES: void get_power(int exponent, Fp^ power, int^ found) {
  power->f = exponent;
  *found = exponent;
}

int use() {
  Fp p;
  int n = 0;
  get_power(3, &p, &n);
  // CHECK-FIXES: get_power(3, ^p, ^n);
  return n;
}

// A call that doesn't pass '&x' still keeps the pointer.
void keep(int* out) { *out = 1; }
// CHECK-MESSAGES: :[[@LINE-1]]:16: warning: parameter 'out' is only dereferenced; as a borrow it is 'int^', and each call site passes '^x' instead of '&x'
void pass_on(int* p) { keep(p); }
