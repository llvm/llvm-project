#ifndef REDUNDANT_OVERRIDE_HEADER_H
#define REDUNDANT_OVERRIDE_HEADER_H

struct HeaderBase {
  virtual void f() {}
  virtual int value(int n) const { return n; }
};

struct HeaderDerived : HeaderBase {
  void f() override;
  int value(int n) const override;
};
// CHECK-FIXES: struct HeaderDerived : HeaderBase {
// CHECK-FIXES-NOT: f()
// CHECK-FIXES-NOT: value(
// CHECK-FIXES: };

struct HeaderVisibility : protected HeaderBase {
  void f() override;
};
// CHECK-FIXES: struct HeaderVisibility : protected HeaderBase {
// CHECK-FIXES-NEXT: void f() override;

struct HeaderConditional : HeaderBase {
  void f() override;
};
#ifdef DEBUG
inline void HeaderConditional::f() {
  HeaderBase::f();
  HeaderBase::f();
}
#else
inline void HeaderConditional::f() { HeaderBase::f(); }
#endif
// CHECK-FIXES: struct HeaderConditional : HeaderBase {
// CHECK-FIXES-NEXT: void f() override;
// CHECK-FIXES: inline void HeaderConditional::f() {
// CHECK-FIXES-NEXT: HeaderBase::f();
// CHECK-FIXES-NEXT: HeaderBase::f();
// CHECK-FIXES: inline void HeaderConditional::f() { HeaderBase::f(); }

#endif
