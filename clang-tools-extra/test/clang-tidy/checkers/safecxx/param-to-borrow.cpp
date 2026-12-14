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

// A written parameter of a function that callers in other translation
// units could call is reported without a fix.
void grow(Rect& r) { r.w += 1; }
// CHECK-MESSAGES: :[[@LINE-1]]:17: warning: parameter 'r' is written through; as a borrow it is 'Rect^', and each call site borrows its argument with '^'
// CHECK-FIXES: void grow(Rect& r) { r.w += 1; }

// With internal linkage every call is here, and each one borrows its
// argument: 'mut x' and '&x' become '^x'.
static void bump(Rect& r, int& n) { r.w += 1; n = n + 1; }
// CHECK-MESSAGES: :[[@LINE-1]]:24: warning: parameter 'r' can be the borrow 'Rect^'
// CHECK-MESSAGES: :[[@LINE-2]]:32: warning: parameter 'n' can be the borrow 'int^'
// CHECK-FIXES: static void bump(Rect^ r, int^ n) { r.w += 1; *n = *n + 1; }
int use_bump() { Rect local{1, 2}; int counts[2] = {}; bump(mut local, mut counts[1]); bump(&local, &counts[0]); return local.w; }
// CHECK-FIXES: int use_bump() { Rect local{1, 2}; int counts[2] = {}; bump(^local, ^counts[1]); bump(^local, ^counts[0]); return local.w; }

// A pointer that is only dereferenced becomes a borrow, and '&x' at each
// call becomes 'x' for a shared borrow or '^x' for a mutable one.
static int read_ptr(const Rect* p) { return p->w + (*p).h; }
// CHECK-MESSAGES: :[[@LINE-1]]:33: warning: parameter 'p' can be the borrow 'const Rect^'
// CHECK-FIXES: static int read_ptr(const Rect^ p) { return p->w + (*p).h; }
static void write_ptr(Rect* p) { p->w = 2; }
// CHECK-MESSAGES: :[[@LINE-1]]:29: warning: parameter 'p' can be the borrow 'Rect^'
// CHECK-FIXES: static void write_ptr(Rect^ p) { p->w = 2; }
static int read_unwritten(Rect* p) { return p->w; }
// CHECK-MESSAGES: :[[@LINE-1]]:33: warning: parameter 'p' can be the borrow 'const Rect^'
// CHECK-FIXES: static int read_unwritten(const Rect^ p) { return p->w; }
int use_ptrs() { Rect r{1, 2}; write_ptr(&r); return read_ptr(&r) + read_unwritten(&r); }
// CHECK-FIXES: int use_ptrs() { Rect r{1, 2}; write_ptr(^r); return read_ptr(r) + read_unwritten(r); }

// A pointer of a function with external linkage, or one called with
// something other than '&x', is reported without a fix.
int ext_ptr(const Rect* p) { return p->w; }
// CHECK-MESSAGES: :[[@LINE-1]]:25: warning: parameter 'p' is only dereferenced; as a borrow it is 'const Rect^', and each call site passes 'x' instead of '&x'
static int maybe(Rect* p) { return p->w++; }
// CHECK-MESSAGES: :[[@LINE-1]]:24: warning: parameter 'p' is only dereferenced; as a borrow it is 'Rect^', and each call site passes '^x' instead of '&x'
int use_maybe() { return maybe(nullptr); }

// A function whose address is taken may be called from anywhere.
static void reset(Rect& r) { r.w = 0; }
// CHECK-MESSAGES: :[[@LINE-1]]:25: warning: parameter 'r' is written through; as a borrow it is 'Rect^'
void (*reset_ptr)(Rect&) = &reset;

// A call where the safety feature is off can't spell a borrow.
static void tick(int* p) { *p = *p + 1; }
// CHECK-MESSAGES: :[[@LINE-1]]:23: warning: parameter 'p' is only dereferenced; as a borrow it is 'int^', and each call site passes '^x' instead of '&x'
#feature off safety
void legacy_tick() { int n = 0; tick(&n); }
#feature on safety

// A pointer used as a pointer, a string, or an untyped pointer stays.
static const Rect* identity(const Rect* p) { return p; }
static int next_w(const Rect* p) { return (p + 1)->w; }
static int first_char(const char* s) { return *s; }
int use_pointers() { Rect r[2] = {}; return identity(&r[0])->w + next_w(&r[0]) + first_char("x"); }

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

// A const reference that binds a temporary or a base subobject at a call
// stays; a borrow binds neither. One bound only to lvalues becomes a borrow.
struct Label { int n; Label(const char* s) : n(*s) {} };
static int label_size(const Label& l) { return l.n; }
// CHECK-FIXES: static int label_size(const Label& l) { return l.n; }
struct Square : Rect {};
static int rect_w(const Rect& r) { return r.w; }
// CHECK-FIXES: static int rect_w(const Rect& r) { return r.w; }
int use_labels() { Square sq{}; return label_size("x") + rect_w(sq); }
static int label_n(const Label& l) { return l.n; }
// CHECK-MESSAGES: :[[@LINE-1]]:33: warning: parameter 'l' can be the borrow 'const Label^'
// CHECK-FIXES: static int label_n(const Label^ l) { return l.n; }
int use_label_n() { Label l("y"); return label_n(l); }
