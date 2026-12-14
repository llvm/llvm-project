// RUN: %check_clang_tidy -std=c++20-or-later %s safecxx-param-to-borrow %t

struct Rect { int w; int h; int area() const { return w * h; } };
struct Scale { int factor; };

// Outside the safety feature, nothing is suggested.
int legacy(const Rect& r) { return r.w; }

#feature on safety

int area(const Rect& r, Scale& s) {
  // CHECK-MESSAGES: :[[@LINE-1]]:22: warning: parameter 'r' can be the borrow 'const Rect^' [safecxx-param-to-borrow]
  // CHECK-MESSAGES: :[[@LINE-2]]:32: warning: parameter 's' can be the borrow 'const Scale^' [safecxx-param-to-borrow]
  // CHECK-FIXES: int area(const Rect^ r, const Scale^ s) {
  return r.w * r.h * s.factor + r.area();
}

int twice(const int& n) {
  // CHECK-MESSAGES: :[[@LINE-1]]:22: warning: parameter 'n' can be the borrow 'const int^'
  // CHECK-FIXES: int twice(const int^ n) {
  return n + n;
  // CHECK-FIXES: return *n + *n;
}

int first(const int (&a)[3]) { return a[0]; }

struct Vec { int data[4]; int operator[](int i) const { return data[i]; } };
int at(const Vec& v, int i) {
  // CHECK-MESSAGES: :[[@LINE-1]]:19: warning: parameter 'v' can be the borrow 'const Vec^'
  return v[i];
  // CHECK-FIXES: return (*v)[i];
}

// Every declaration is rewritten.
int decl_twice(const Rect& r);
// CHECK-FIXES: int decl_twice(const Rect^ r);
int decl_twice(const Rect& r) { return r.w; }
// CHECK-MESSAGES: :[[@LINE-1]]:28: warning: parameter 'r' can be the borrow 'const Rect^'
// CHECK-FIXES: int decl_twice(const Rect^ r) { return r.w; }

// A member function with an explicit object parameter takes the object as
// an argument; '.' still reaches it through the borrow.
struct Shape { int s; int size(const self^) safe { return self->s; } };
int shape_size(const Shape& sh) { return sh.size() + sh.s; }
// CHECK-MESSAGES: :[[@LINE-1]]:29: warning: parameter 'sh' can be the borrow 'const Shape^'
// CHECK-FIXES: int shape_size(const Shape^ sh) { return sh.size() + sh.s; }

// A written parameter is reported without a fix.
void grow(Rect& r) { r.w += 1; }
// CHECK-MESSAGES: :[[@LINE-1]]:17: warning: parameter 'r' is written through; as a borrow it is 'Rect^', and each call site borrows its argument with '^'
// CHECK-FIXES: void grow(Rect& r) { r.w += 1; }

// Aliases the borrow checker couldn't follow keep the reference.
const int* address(const int& n) { return &n; }
const int& pass_through(const int& n) { return n; }
int bound(const int& n) { const int& m = n; return m; }
int captured(const int& n) { return [&] { return n; }(); }
struct Holder { const int& ref; Holder(const int& n) : ref(n) {} };

// Signatures fixed by the language stay.
struct Copyable {
  int v;
  Copyable(const Copyable& other) : v(other.v) {}
  bool operator==(const Copyable& other) const { return v == other.v; }
};
struct Base { virtual int get(const Rect& r) { return r.w; } };
int with_default(const int& n = 1) { return n; }
