// RUN: %check_clang_tidy -std=c++11-or-later %s performance-unnecessary-const-ref-param %t -- \
// RUN:   -config="{CheckOptions: {performance-unnecessary-const-ref-param.ValueTypes: '^::View$;^::ns::Handle$;^::Span$;^::AliasOfInt$;^::Late$;Id$'}}"

struct View {
  const char *Data;
  unsigned long Size;
  unsigned long size() const { return Size; }
};

namespace ns {
struct Handle {
  int Value;
};
} // namespace ns

template <typename T> struct Span {
  T *Data;
  unsigned long Size;
};

struct Other {
  int Value;
};

using AliasOfInt = int;
using ViewAlias = View;
using ConstView = const View;
using ViewRef = const View &;
struct NodeId {
  int Value;
};

void use(const View &V);
// CHECK-FIXES: void use(const View &V);

// Basic cases.

void positive(const View &V) { use(V); }
// CHECK-MESSAGES: :[[@LINE-1]]:27: warning: the parameter 'V' of type 'View' is cheap to copy; consider passing it by value instead of by const reference [performance-unnecessary-const-ref-param]
// CHECK-FIXES: void positive(View V) { use(V); }

void positiveEastConst(View const &V) { use(V); }
// CHECK-MESSAGES: :[[@LINE-1]]:36: warning: the parameter 'V' of type 'View'
// CHECK-FIXES: void positiveEastConst(View V) { use(V); }

void positiveLeftAmp(const View& V) { use(V); }
// CHECK-MESSAGES: :[[@LINE-1]]:34: warning: the parameter 'V' of type 'View'
// CHECK-FIXES: void positiveLeftAmp(View V) { use(V); }

void positiveEastConstLeftAmp(View const& V) { use(V); }
// CHECK-MESSAGES: :[[@LINE-1]]:43: warning: the parameter 'V' of type 'View'
// CHECK-FIXES: void positiveEastConstLeftAmp(View V) { use(V); }

void positiveMiddleAmp(const View & V) { use(V); }
// CHECK-MESSAGES: :[[@LINE-1]]:37: warning: the parameter 'V' of type 'View'
// CHECK-FIXES: void positiveMiddleAmp(View V) { use(V); }

void positiveNoSpace(const View&V) { use(V); }
// CHECK-MESSAGES: :[[@LINE-1]]:33: warning: the parameter 'V' of type 'View'
// CHECK-FIXES: void positiveNoSpace(View V) { use(V); }

void positiveUnnamed(const View &, int) {}
// CHECK-MESSAGES: :[[@LINE-1]]:34: warning: the parameter #1 of type 'View'
// CHECK-FIXES: void positiveUnnamed(View, int) {}

void positiveUnnamedEastConst(int, View const &) {}
// CHECK-MESSAGES: :[[@LINE-1]]:48: warning: the parameter #2 of type 'View'
// CHECK-FIXES: void positiveUnnamedEastConst(int, View) {}

void positiveDefault(const View &V = View()) { use(V); }
// CHECK-MESSAGES: :[[@LINE-1]]:34: warning: the parameter 'V' of type 'View'
// CHECK-FIXES: void positiveDefault(View V = View()) { use(V); }

void positiveTwo(const View &A, int I, const ns::Handle &B) {}
// CHECK-MESSAGES: :[[@LINE-1]]:30: warning: the parameter 'A' of type 'View'
// CHECK-MESSAGES: :[[@LINE-2]]:58: warning: the parameter 'B' of type 'ns::Handle'
// CHECK-FIXES: void positiveTwo(View A, int I, ns::Handle B) {}

void positiveTemplateArg(const Span<const int> &S) {}
// CHECK-MESSAGES: :[[@LINE-1]]:49: warning: the parameter 'S' of type 'Span<const int>'
// CHECK-FIXES: void positiveTemplateArg(Span<const int> S) {}

// Names are matched against the alias the type is spelled with and against
// the type it stands for.

void positiveAlias(const ViewAlias &V) {}
// CHECK-MESSAGES: :[[@LINE-1]]:37: warning: the parameter 'V' of type 'ViewAlias'
// CHECK-FIXES: void positiveAlias(ViewAlias V) {}

void positiveScalarAlias(const AliasOfInt &I) {}
// CHECK-MESSAGES: :[[@LINE-1]]:44: warning: the parameter 'I' of type 'AliasOfInt'
// CHECK-FIXES: void positiveScalarAlias(AliasOfInt I) {}

void positiveUnqualifiedRegex(const NodeId &N) {}
// CHECK-MESSAGES: :[[@LINE-1]]:45: warning: the parameter 'N' of type 'NodeId'
// CHECK-FIXES: void positiveUnqualifiedRegex(NodeId N) {}

// The qualifier is part of the alias, so only the reference is removed.
void positiveConstAlias(ConstView &V) {}
// CHECK-MESSAGES: :[[@LINE-1]]:36: warning: the parameter 'V' of type 'View'
// CHECK-FIXES: void positiveConstAlias(ConstView V) {}

// A reference that is part of an alias is not reported.
void negativeRefAlias(ViewRef V) {}

// Every declaration is rewritten.

void redeclared(const View &V);
// CHECK-FIXES: void redeclared(View V);
void redeclared(const View &);
// CHECK-FIXES: void redeclared(View);
void redeclared(const View &V) { use(V); }
// CHECK-MESSAGES: :[[@LINE-1]]:29: warning: the parameter 'V' of type 'View'
// CHECK-FIXES: void redeclared(View V) { use(V); }

struct Class {
  void method(const View &V) const;
  // CHECK-FIXES: void method(View V) const;
  static void staticMethod(const View &V) { use(V); }
  // CHECK-MESSAGES: :[[@LINE-1]]:40: warning: the parameter 'V' of type 'View'
  // CHECK-FIXES: static void staticMethod(View V) { use(V); }
  Class(const View &V) : Member(V) {}
  // CHECK-MESSAGES: :[[@LINE-1]]:21: warning: the parameter 'V' of type 'View'
  // CHECK-FIXES: Class(View V) : Member(V) {}
  View Member;
};

void Class::method(const View &V) const { use(V); }
// CHECK-MESSAGES: :[[@LINE-1]]:32: warning: the parameter 'V' of type 'View'
// CHECK-FIXES: void Class::method(View V) const { use(V); }

void callsStatic() { Class::staticMethod(View()); }

// Templates are reported once, on the template.

template <typename T> void positiveTemplate(const View &V, const T &Value) {}
// CHECK-MESSAGES: :[[@LINE-1]]:57: warning: the parameter 'V' of type 'View'
// CHECK-FIXES: template <typename T> void positiveTemplate(View V, const T &Value) {}

template <typename T> void positiveDependent(const Span<T> &S) {}
// CHECK-MESSAGES: :[[@LINE-1]]:61: warning: the parameter 'S' of type 'Span<T>'
// CHECK-FIXES: template <typename T> void positiveDependent(Span<T> S) {}

void instantiate() {
  positiveTemplate(View(), 1);
  positiveTemplate(View(), 1.0);
  positiveDependent(Span<int>());
}

void positiveLambda() {
  auto L = [](const View &V) { use(V); };
  // CHECK-MESSAGES: :[[@LINE-1]]:27: warning: the parameter 'V' of type 'View'
  // CHECK-FIXES: auto L = [](View V) { use(V); };
  L(View());
}

// A virtual function is reported without a fix; its overrides are not
// reported at all.

struct Base {
  virtual void virtualMethod(const View &V) {}
  // CHECK-MESSAGES: :[[@LINE-1]]:42: warning: the parameter 'V' of type 'View'
  // CHECK-FIXES: virtual void virtualMethod(const View &V) {}
};

struct Derived : Base {
  void virtualMethod(const View &V) override {}
};

// Macros are reported without a fix.

#define CONST_VIEW_REF const View &
void positiveMacro(CONST_VIEW_REF V) {}
// CHECK-MESSAGES: :[[@LINE-1]]:35: warning: the parameter 'V' of type 'View'
// CHECK-FIXES: void positiveMacro(CONST_VIEW_REF V) {}

// Negative cases.

void negativeOtherType(const Other &O) {}
void negativeValue(View V) {}
void negativeNonConst(View &V) {}
void negativeRValue(const View &&V) {}
void negativeVolatile(const volatile View &V) {}
void negativePointer(const View *V) {}
void negativeDeclarationOnly(const View &V);

struct Copyable {
  Copyable(const Copyable &Other) : Value(Other.Value) {}
  Copyable &operator=(const Copyable &Other) {
    Value = Other.Value;
    return *this;
  }
  NodeId Value;
};

struct CopyableId {
  CopyableId(const CopyableId &Other) : Value(Other.Value) {}
  CopyableId &operator=(const CopyableId &Other) {
    Value = Other.Value;
    return *this;
  }
  int Value;
};

template <typename T> void negativeTemplateParam(const T &Value) {}
void instantiateNegative() { negativeTemplateParam(View()); }

template <typename T> void specialized(const View &V, T Value);
template <> void specialized(const View &V, int Value) {}

// A pointer or reference to the parameter may outlive the call.

const View &negativeReturned(const View &V) { return V; }
const View *negativeAddress(const View &V) { return &V; }
void negativeReferenceVar(const View &V) {
  const View &R = V;
  use(R);
}
unsigned long negativeCapture(const View &V) {
  auto L = [&] { return V.size(); };
  return L();
}
struct Holder {
  Holder(const View &V) : Ref(V) {}
  const View &Ref;
};

View positiveReturnedByValue(const View &V) { return V; }
// CHECK-MESSAGES: :[[@LINE-1]]:42: warning: the parameter 'V' of type 'View'
// CHECK-FIXES: View positiveReturnedByValue(View V) { return V; }

unsigned long positiveCaptureByCopy(const View &V) {
  // CHECK-MESSAGES: :[[@LINE-1]]:49: warning: the parameter 'V' of type 'View'
  // CHECK-FIXES: unsigned long positiveCaptureByCopy(View V) {
  auto L = [V] { return V.size(); };
  return L();
}

// A function whose address is taken keeps its signature.

void negativeAddressTaken(const View &V) {}
void (*Pointer)(const View &) = negativeAddressTaken;

struct Callbacks {
  void negativeMemberPointer(const View &V) {}
};
void (Callbacks::*MemberPointer)(const View &) =
    &Callbacks::negativeMemberPointer;

void positiveOnlyCalled(const View &V) {}
// CHECK-MESSAGES: :[[@LINE-1]]:37: warning: the parameter 'V' of type 'View'
// CHECK-FIXES: void positiveOnlyCalled(View V) {}
void callsIt() { positiveOnlyCalled(View()); }

// A reference parameter may name a type that is only declared, but a value
// parameter of a function definition may not.

struct Late;
void negativeIncomplete(const Late &L) {}
template <typename T> void negativeIncompleteTemplate(const Late &L, T Value) {}
struct Late {
  int Value;
};
void positiveComplete(const Late &L) {}
// CHECK-MESSAGES: :[[@LINE-1]]:35: warning: the parameter 'L' of type 'Late'
// CHECK-FIXES: void positiveComplete(Late L) {}

// The users of a trait may depend on the exact signature of its members.

template <typename T> struct Traits {
  static void output(const View &V) {}
  // CHECK-MESSAGES: :[[@LINE-1]]:34: warning: the parameter 'V' of type 'View'
  // CHECK-FIXES: static void output(View V) {}
};
template <> struct Traits<View> {
  static void output(const View &V) {}
  static void declared(const View &V);
};
void Traits<View>::declared(const View &V) {}
template <typename T> struct Traits<T *> {
  static void output(const View &V) {}
};

// A range-based for loop binds a reference to the parameter, but the
// reference does not outlive the loop.
struct Range {
  const int *begin() const;
  const int *end() const;
};
using RangeId = Range;
int positiveRangeFor(const RangeId &R) {
  int Sum = 0;
  for (const int &I : R)
    Sum += I;
  return Sum;
}
// CHECK-MESSAGES: :[[@LINE-6]]:37: warning: the parameter 'R' of type 'RangeId'
// CHECK-FIXES: int positiveRangeFor(RangeId R) {

// A member type alias is part of the interface of its class, which may be a
// trait. It is only matched if the alias itself is listed.

struct Container {
  using key_type = View;
  using KeyId = View;
  static void negativeMemberAlias(const key_type &Key) {}
  static void positiveListedMemberAlias(const KeyId &Key) {}
  // CHECK-MESSAGES: :[[@LINE-1]]:54: warning: the parameter 'Key' of type 'KeyId'
  // CHECK-FIXES: static void positiveListedMemberAlias(KeyId Key) {}
};
void negativeQualifiedMemberAlias(const Container::key_type &Key) {}
using KeyAlias = Container::key_type;
void negativeAliasOfMemberAlias(const KeyAlias &Key) {}

// Other kinds of function.

struct WithFriend {
  friend void positiveFriend(const View &V) {}
  // CHECK-MESSAGES: :[[@LINE-1]]:42: warning: the parameter 'V' of type 'View'
  // CHECK-FIXES: friend void positiveFriend(View V) {}
};

template <typename T> struct ClassTemplate {
  void method(const View &V);
  // CHECK-FIXES: void method(View V);
};
template <typename T> void ClassTemplate<T>::method(const View &V) {}
// CHECK-MESSAGES: :[[@LINE-1]]:65: warning: the parameter 'V' of type 'View'
// CHECK-FIXES: template <typename T> void ClassTemplate<T>::method(View V) {}

bool operator==(const View &A, const View &B) { return A.Size == B.Size; }
// CHECK-MESSAGES: :[[@LINE-1]]:29: warning: the parameter 'A' of type 'View'
// CHECK-MESSAGES: :[[@LINE-2]]:44: warning: the parameter 'B' of type 'View'
// CHECK-FIXES: bool operator==(View A, View B) { return A.Size == B.Size; }

struct WithOperators {
  WithOperators &operator+=(const View &V) { return *this; }
  // CHECK-MESSAGES: :[[@LINE-1]]:41: warning: the parameter 'V' of type 'View'
  // CHECK-FIXES: WithOperators &operator+=(View V) { return *this; }
  void operator()(const View &V) const {}
  // CHECK-MESSAGES: :[[@LINE-1]]:31: warning: the parameter 'V' of type 'View'
  // CHECK-FIXES: void operator()(View V) const {}
};

template <typename... Ts>
void positiveVariadic(const View &V, const Ts &...Rest) {}
// CHECK-MESSAGES: :[[@LINE-1]]:35: warning: the parameter 'V' of type 'View'
// CHECK-FIXES: void positiveVariadic(View V, const Ts &...Rest) {}

// The name of a function with C linkage does not encode its parameter types,
// so a caller that still passes a reference would not fail to link.

extern "C" void negativeExternC(const View &V) {}
extern "C" {
void negativeExternCBlock(const View &V) {}
}
