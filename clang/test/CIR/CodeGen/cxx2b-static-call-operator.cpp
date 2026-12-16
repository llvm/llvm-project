// RUN: %clang_cc1 -std=c++23 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -std=c++23 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -std=c++23 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefix=LLVM

// C++23 static call operator (P1169R4) and static subscript operator
// (P2589R1).  Both produce CXXOperatorCallExpr nodes whose callee
// resolves to a static CXXMethodDecl.  Such calls must be emitted as
// ordinary static-function calls (no `this` argument) rather than
// routed through the member-call path.

struct CallFunctor {
  static int operator()(int x, int y) { return x + y; }
};

struct SubscriptFunctor {
  static int operator[](int x, int y) { return x + y; }
};

CallFunctor make_functor() { return {}; }

// Object form: `f(...)` where `f` is a named CallFunctor.

int call_static_call_operator() {
  CallFunctor f;
  return f(101, 102);
}

// CIR-LABEL: cir.func{{.*}} @_Z25call_static_call_operatorv()
// CIR:         %{{.+}} = cir.call @_ZN11CallFunctorclEii(%{{.+}}, %{{.+}})
// CIR-NOT:     cir.call @_ZN11CallFunctorclEii(%{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}})

// LLVM-LABEL: define {{.*}} i32 @_Z25call_static_call_operatorv()
// LLVM:         %{{.+}} = call {{.*}}i32 @_ZN11CallFunctorclEii(i32 {{.*}}101, i32 {{.*}}102)

// Temporary form: `CallFunctor{}(...)` — exercises the emitIgnoredExpr
// path for the object expression (ctor of the temporary).

int call_static_call_on_temporary() {
  return CallFunctor{}(201, 202);
}

// CIR-LABEL: cir.func{{.*}} @_Z29call_static_call_on_temporaryv()
// CIR:         %{{.+}} = cir.call @_ZN11CallFunctorclEii(%{{.+}}, %{{.+}})

// LLVM-LABEL: define {{.*}} i32 @_Z29call_static_call_on_temporaryv()
// LLVM:         %{{.+}} = call {{.*}}i32 @_ZN11CallFunctorclEii(i32 {{.*}}201, i32 {{.*}}202)

// Returned-temporary form: `make_functor()(...)`.  This is the
// common shape in libcxx where a projection / comparator is built
// and immediately applied.  The object expression has a real side
// effect — emitIgnoredExpr must still call make_functor() before
// the static-operator call runs.

int call_static_call_on_returned_temp() {
  return make_functor()(301, 302);
}

// CIR-LABEL: cir.func{{.*}} @_Z33call_static_call_on_returned_tempv()
// CIR:         cir.call @_Z12make_functorv()
// CIR:         %{{.+}} = cir.call @_ZN11CallFunctorclEii(%{{.+}}, %{{.+}})

// LLVM-LABEL: define {{.*}} i32 @_Z33call_static_call_on_returned_tempv()
// LLVM:         call {{.*}} @_Z12make_functorv()
// LLVM:         %{{.+}} = call {{.*}}i32 @_ZN11CallFunctorclEii(i32 {{.*}}301, i32 {{.*}}302)

// Member-call syntax: `f.operator()(...)`.  Goes through
// emitCXXMemberCallExpr (CXXMemberCallExpr, not CXXOperatorCallExpr),
// but should still emit a 2-arg static call — verifies that the
// member-call dispatcher also handles static call operators.

int call_static_call_member_form() {
  CallFunctor f;
  return f.operator()(801, 802);
}

// CIR-LABEL: cir.func{{.*}} @_Z28call_static_call_member_formv()
// CIR:         %{{.+}} = cir.call @_ZN11CallFunctorclEii(%{{.+}}, %{{.+}})

// LLVM-LABEL: define {{.*}} i32 @_Z28call_static_call_member_formv()
// LLVM:         %{{.+}} = call {{.*}}i32 @_ZN11CallFunctorclEii(i32 {{.*}}801, i32 {{.*}}802)

// Qualified form: `Functor::operator()(...)`.  This is a plain
// CallExpr (no implicit object), so it falls through to emitCall
// without going through emitCallExpr's CXXOperatorCallExpr branch.

int call_static_call_qualified_form() {
  return CallFunctor::operator()(901, 902);
}

// CIR-LABEL: cir.func{{.*}} @_Z31call_static_call_qualified_formv()
// CIR:         %{{.+}} = cir.call @_ZN11CallFunctorclEii(%{{.+}}, %{{.+}})

// LLVM-LABEL: define {{.*}} i32 @_Z31call_static_call_qualified_formv()
// LLVM:         %{{.+}} = call {{.*}}i32 @_ZN11CallFunctorclEii(i32 {{.*}}901, i32 {{.*}}902)

// Static subscript: object form.

int call_static_subscript_operator() {
  SubscriptFunctor f;
  return f[401, 402];
}

// CIR-LABEL: cir.func{{.*}} @_Z30call_static_subscript_operatorv()
// CIR:         %{{.+}} = cir.call @_ZN16SubscriptFunctorixEii(%{{.+}}, %{{.+}})

// LLVM-LABEL: define {{.*}} i32 @_Z30call_static_subscript_operatorv()
// LLVM:         %{{.+}} = call {{.*}}i32 @_ZN16SubscriptFunctorixEii(i32 {{.*}}401, i32 {{.*}}402)

// Static subscript: temporary form.

int call_static_subscript_on_temporary() {
  return SubscriptFunctor{}[501, 502];
}

// CIR-LABEL: cir.func{{.*}} @_Z34call_static_subscript_on_temporaryv()
// CIR:         %{{.+}} = cir.call @_ZN16SubscriptFunctorixEii(%{{.+}}, %{{.+}})

// LLVM-LABEL: define {{.*}} i32 @_Z34call_static_subscript_on_temporaryv()
// LLVM:         %{{.+}} = call {{.*}}i32 @_ZN16SubscriptFunctorixEii(i32 {{.*}}501, i32 {{.*}}502)

// Static lambda: `[](int, int) static {...}` produces a closure type
// with a static operator(); the call site is a CXXOperatorCallExpr
// that resolves to that static operator().

auto get_static_lambda() { return [](int x, int y) static { return x + y; }; }

int call_static_lambda_operator() {
  return get_static_lambda()(601, 602);
}

// CIR-LABEL: cir.func{{.*}} @_Z27call_static_lambda_operatorv()
// CIR:         cir.call @_Z17get_static_lambdav()
// CIR:         cir.call @{{.*}}get_static_lambda{{.*}}clEii(%{{.+}}, %{{.+}})

// LLVM-LABEL: define {{.*}} i32 @_Z27call_static_lambda_operatorv()
// LLVM:         call {{.*}}@_Z17get_static_lambdav()
// LLVM:         call {{.*}}get_static_lambda{{.*}}clEii{{.*}}601{{.*}}602

// Static operators inherited from a base class.

struct InheritedBase {
  static int operator()(int x) { return x; }
  static int operator[](int x) { return x; }
};
struct InheritedDerived : InheritedBase {};
constexpr InheritedDerived inheritedObj = {};

int call_inherited_static_call_operator() { return inheritedObj(1001); }

// CIR-LABEL: cir.func{{.*}} @_Z35call_inherited_static_call_operatorv()
// CIR:         cir.get_global @_ZL12inheritedObj : !cir.ptr<!rec_InheritedDerived>
// CIR-NEXT:    %[[ARG:.+]] = cir.const #cir.int<1001> : !s32i
// CIR-NEXT:    %{{.+}} = cir.call @_ZN13InheritedBaseclEi(%[[ARG]]) : (!s32i {llvm.noundef}) -> (!s32i {llvm.noundef})

// LLVM-LABEL: define dso_local noundef i32 @_Z35call_inherited_static_call_operatorv()
// LLVM-NOT:     {{getelementptr|load}}
// LLVM:         %{{.+}} = call noundef i32 @_ZN13InheritedBaseclEi(i32 noundef 1001)

int call_inherited_static_subscript() { return inheritedObj[1002]; }

// CIR-LABEL: cir.func{{.*}} @_Z31call_inherited_static_subscriptv()
// CIR:         cir.get_global @_ZL12inheritedObj : !cir.ptr<!rec_InheritedDerived>
// CIR-NEXT:    %[[ARG:.+]] = cir.const #cir.int<1002> : !s32i
// CIR-NEXT:    %{{.+}} = cir.call @_ZN13InheritedBaseixEi(%[[ARG]]) : (!s32i {llvm.noundef}) -> (!s32i {llvm.noundef})

// LLVM-LABEL: define dso_local noundef i32 @_Z31call_inherited_static_subscriptv()
// LLVM-NOT:     {{getelementptr|load}}
// LLVM:         %{{.+}} = call noundef i32 @_ZN13InheritedBaseixEi(i32 noundef 1002)

int call_inherited_through_pointer(InheritedDerived *p) { return (*p)(1003); }

// CIR-LABEL: cir.func{{.*}} @_Z30call_inherited_through_pointerP16InheritedDerived(
// CIR:         cir.load deref align(8) %{{.+}} : !cir.ptr<!cir.ptr<!rec_InheritedDerived>>, !cir.ptr<!rec_InheritedDerived>
// CIR-NEXT:    %[[ARG:.+]] = cir.const #cir.int<1003> : !s32i
// CIR-NEXT:    %{{.+}} = cir.call @_ZN13InheritedBaseclEi(%[[ARG]]) : (!s32i {llvm.noundef}) -> (!s32i {llvm.noundef})

// LLVM-LABEL: define dso_local noundef i32 @_Z30call_inherited_through_pointerP16InheritedDerived(ptr noundef %{{.+}})
// LLVM:         load ptr, ptr %{{.+}}, align 8
// LLVM-NEXT:    %{{.+}} = call noundef i32 @_ZN13InheritedBaseclEi(i32 noundef 1003)

// A member-template static operator() in a class template base.

template <class Self> struct TemplateBase {
  template <class T> static int operator()(T x) { return x; }
};
struct TemplateDerived : TemplateBase<TemplateDerived> {};
constexpr TemplateDerived templateObj = {};

int call_template_base_static_call_operator() { return templateObj(1004); }

// CIR-LABEL: cir.func{{.*}} @_Z39call_template_base_static_call_operatorv()
// CIR:         cir.get_global @_ZL11templateObj : !cir.ptr<!rec_TemplateDerived>
// CIR-NEXT:    %[[ARG:.+]] = cir.const #cir.int<1004> : !s32i
// CIR-NEXT:    %{{.+}} = cir.call @_ZN12TemplateBaseI15TemplateDerivedEclIiEEiT_(%[[ARG]]) : (!s32i {llvm.noundef}) -> (!s32i {llvm.noundef})

// LLVM-LABEL: define dso_local noundef i32 @_Z39call_template_base_static_call_operatorv()
// LLVM-NOT:     {{getelementptr|load}}
// LLVM:         %{{.+}} = call noundef i32 @_ZN12TemplateBaseI15TemplateDerivedEclIiEEiT_(i32 noundef 1004)

// No derived-to-base conversion through a virtual or non-zero-offset base.

struct OtherBase {
  int o;
};
struct NonEmptyBase {
  int b;
  static int operator()(int x) { return x; }
};
struct OffsetBaseDerived : OtherBase, NonEmptyBase {
  int n;
};
struct VirtualDerived : virtual InheritedBase {};

int call_through_offset_base(OffsetBaseDerived &d) { return d(1005); }

// CIR-LABEL: cir.func{{.*}} @_Z24call_through_offset_baseR17OffsetBaseDerived(
// CIR:         cir.load %{{.+}} : !cir.ptr<!cir.ptr<!rec_OffsetBaseDerived>>, !cir.ptr<!rec_OffsetBaseDerived>
// CIR-NEXT:    %[[ARG:.+]] = cir.const #cir.int<1005> : !s32i
// CIR-NEXT:    %{{.+}} = cir.call @_ZN12NonEmptyBaseclEi(%[[ARG]]) : (!s32i {llvm.noundef}) -> (!s32i {llvm.noundef})

// LLVM-LABEL: define dso_local noundef i32 @_Z24call_through_offset_baseR17OffsetBaseDerived(ptr noundef nonnull align 4 dereferenceable(12) %{{.+}})
// LLVM:         load ptr, ptr %{{.+}}, align 8
// LLVM-NEXT:    %{{.+}} = call noundef i32 @_ZN12NonEmptyBaseclEi(i32 noundef 1005)

int call_through_virtual_base(VirtualDerived &d) { return d(1006); }

// CIR-LABEL: cir.func{{.*}} @_Z25call_through_virtual_baseR14VirtualDerived(
// CIR:         cir.load %{{.+}} : !cir.ptr<!cir.ptr<!rec_VirtualDerived>>, !cir.ptr<!rec_VirtualDerived>
// CIR-NEXT:    %[[ARG:.+]] = cir.const #cir.int<1006> : !s32i
// CIR-NEXT:    %{{.+}} = cir.call @_ZN13InheritedBaseclEi(%[[ARG]]) : (!s32i {llvm.noundef}) -> (!s32i {llvm.noundef})

// LLVM-LABEL: define dso_local noundef i32 @_Z25call_through_virtual_baseR14VirtualDerived(ptr noundef nonnull align 8 dereferenceable(8) %{{.+}})
// LLVM:         load ptr, ptr %{{.+}}, align 8
// LLVM-NEXT:    %{{.+}} = call noundef i32 @_ZN13InheritedBaseclEi(i32 noundef 1006)

// A cv-qualified derived object.

int call_through_cv_object(const volatile OffsetBaseDerived &d) {
  return d(1007);
}

// CIR-LABEL: cir.func{{.*}} @_Z22call_through_cv_objectRVK17OffsetBaseDerived(
// CIR:         cir.load %{{.+}} : !cir.ptr<!cir.ptr<!rec_OffsetBaseDerived>>, !cir.ptr<!rec_OffsetBaseDerived>
// CIR-NEXT:    %[[ARG:.+]] = cir.const #cir.int<1007> : !s32i
// CIR-NEXT:    %{{.+}} = cir.call @_ZN12NonEmptyBaseclEi(%[[ARG]]) : (!s32i {llvm.noundef}) -> (!s32i {llvm.noundef})

// LLVM-LABEL: define dso_local noundef i32 @_Z22call_through_cv_objectRVK17OffsetBaseDerived(ptr noundef nonnull align 4 dereferenceable(12) %{{.+}})
// LLVM:         load ptr, ptr %{{.+}}, align 8
// LLVM-NEXT:    %{{.+}} = call noundef i32 @_ZN12NonEmptyBaseclEi(i32 noundef 1007)

// A derived temporary with a non-trivial destructor is created and destroyed.

struct DtorDerived : InheritedBase {
  ~DtorDerived();
};
DtorDerived make_dtor_derived();

int call_on_derived_temporary() { return make_dtor_derived()(1008); }

// CIR-LABEL: cir.func{{.*}} @_Z25call_on_derived_temporaryv()
// CIR:         %[[TMP:.+]] = cir.alloca "ref.tmp0" align(1) : !cir.ptr<!rec_DtorDerived>
// CIR-NEXT:    cir.call @_Z17make_dtor_derivedv(%[[TMP]])
// CIR-NEXT:    cir.cleanup.scope {
// CIR-NEXT:      %[[ARG:.+]] = cir.const #cir.int<1008> : !s32i
// CIR-NEXT:      %{{.+}} = cir.call @_ZN13InheritedBaseclEi(%[[ARG]]) : (!s32i {llvm.noundef}) -> (!s32i {llvm.noundef})
// CIR:         } cleanup normal {
// CIR-NEXT:      cir.call @_ZN11DtorDerivedD1Ev(%[[TMP]])

// LLVM-LABEL: define dso_local noundef i32 @_Z25call_on_derived_temporaryv()
// LLVM:         %[[TMP:.+]] = alloca %struct.DtorDerived, align 1
// LLVM:         call void @_Z17make_dtor_derivedv(ptr dead_on_unwind writable sret(%struct.DtorDerived) align 1 %[[TMP]])
// LLVM:         %{{.+}} = call noundef i32 @_ZN13InheritedBaseclEi(i32 noundef 1008)
// LLVM:         call void @_ZN11DtorDerivedD1Ev(ptr noundef nonnull align 1 dereferenceable(1) %[[TMP]])

// A trivial derived temporary.  Its initializer takes its empty base's address.

int call_on_trivial_derived_temporary() { return InheritedDerived{}(1012); }

// CIR-LABEL: cir.func{{.*}} @_Z33call_on_trivial_derived_temporaryv()
// CIR:         %[[TMP:.+]] = cir.alloca "ref.tmp0" align(1) : !cir.ptr<!rec_InheritedDerived>
// CIR-NEXT:    cir.base_class_addr nonnull %[[TMP]] [0] : !cir.ptr<!rec_InheritedDerived> -> !cir.ptr<!rec_InheritedBase>
// CIR-NEXT:    %[[ARG:.+]] = cir.const #cir.int<1012> : !s32i
// CIR-NEXT:    %{{.+}} = cir.call @_ZN13InheritedBaseclEi(%[[ARG]]) : (!s32i {llvm.noundef}) -> (!s32i {llvm.noundef})

// LLVM-LABEL: define dso_local noundef i32 @_Z33call_on_trivial_derived_temporaryv()
// LLVM:         alloca %struct.InheritedDerived, align 1
// LLVM-NEXT:    %{{.+}} = call noundef i32 @_ZN13InheritedBaseclEi(i32 noundef 1012)

// An object expression with side effects is evaluated.

InheritedDerived &get_inherited_ref();

int call_inherited_on_returned_ref() { return get_inherited_ref()(1009); }

// CIR-LABEL: cir.func{{.*}} @_Z30call_inherited_on_returned_refv()
// CIR:         cir.call @_Z17get_inherited_refv() : () -> (!cir.ptr<!rec_InheritedDerived> {llvm.align = 1 : i64, llvm.dereferenceable = 1 : i64, llvm.nonnull, llvm.noundef})
// CIR-NEXT:    %[[ARG:.+]] = cir.const #cir.int<1009> : !s32i
// CIR-NEXT:    %{{.+}} = cir.call @_ZN13InheritedBaseclEi(%[[ARG]]) : (!s32i {llvm.noundef}) -> (!s32i {llvm.noundef})

// LLVM-LABEL: define dso_local noundef i32 @_Z30call_inherited_on_returned_refv()
// LLVM:         call noundef nonnull align 1 dereferenceable(1) ptr @_Z17get_inherited_refv()
// LLVM-NEXT:    %{{.+}} = call noundef i32 @_ZN13InheritedBaseclEi(i32 noundef 1009)

// A dynamic_cast in the object expression is evaluated.

struct Poly {
  virtual ~Poly();
};
struct PolyDerived : Poly, InheritedBase {};

int call_through_dynamic_cast(Poly &p) {
  return dynamic_cast<PolyDerived &>(p)(1013);
}

// CIR-LABEL: cir.func{{.*}} @_Z25call_through_dynamic_castR4Poly(
// CIR:         %[[DC:.+]] = cir.call @__dynamic_cast(%{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}) nothrow nounwind : (!cir.ptr<!void>, !cir.ptr<!u8i>, !cir.ptr<!u8i>, !s64i) -> !cir.ptr<!void>
// CIR:         cir.call @__cxa_bad_cast()
// CIR:         cir.cast bitcast %[[DC]] : !cir.ptr<!void> -> !cir.ptr<!rec_PolyDerived>
// CIR-NEXT:    %[[ARG:.+]] = cir.const #cir.int<1013> : !s32i
// CIR-NEXT:    %{{.+}} = cir.call @_ZN13InheritedBaseclEi(%[[ARG]]) : (!s32i {llvm.noundef}) -> (!s32i {llvm.noundef})

// LLVM-LABEL: define dso_local noundef i32 @_Z25call_through_dynamic_castR4Poly(ptr noundef nonnull align 8 dereferenceable(8) %{{.+}})
// LLVM:         call ptr @__dynamic_cast(ptr %{{.+}}, ptr @_ZTI4Poly, ptr @_ZTI11PolyDerived, i64 0)
// LLVM:         call void @__cxa_bad_cast()
// LLVM:         %{{.+}} = call noundef i32 @_ZN13InheritedBaseclEi(i32 noundef 1013)

// A volatile object of the operator's own class is not loaded.

int call_static_call_on_volatile_object() {
  volatile CallFunctor f;
  return f(1010, 1011);
}

// CIR-LABEL: cir.func{{.*}} @_Z35call_static_call_on_volatile_objectv()
// CIR:         cir.alloca "f" align(1) : !cir.ptr<!rec_CallFunctor>
// CIR-NEXT:    %[[A:.+]] = cir.const #cir.int<1010> : !s32i
// CIR-NEXT:    %[[B:.+]] = cir.const #cir.int<1011> : !s32i
// CIR-NEXT:    %{{.+}} = cir.call @_ZN11CallFunctorclEii(%[[A]], %[[B]]) : (!s32i {llvm.noundef}, !s32i {llvm.noundef}) -> (!s32i {llvm.noundef})

// LLVM-LABEL: define dso_local noundef i32 @_Z35call_static_call_on_volatile_objectv()
// LLVM:         alloca %struct.CallFunctor, align 1
// LLVM-NEXT:    %{{.+}} = call noundef i32 @_ZN11CallFunctorclEii(i32 noundef 1010, i32 noundef 1011)

// Sanity: an instance call operator on the same TU still routes through
// the member-call path and gets a `this` pointer as the first argument.

struct InstanceFunctor {
  int operator()(int x, int y) const { return x - y; }
};

int call_instance_call_operator() {
  InstanceFunctor f;
  return f(701, 702);
}

// CIR-LABEL: cir.func{{.*}} @_Z27call_instance_call_operatorv()
// CIR:         %{{.+}} = cir.call @_ZNK15InstanceFunctorclEii(%{{.+}}, %{{.+}}, %{{.+}})

// LLVM-LABEL: define {{.*}} i32 @_Z27call_instance_call_operatorv()
// LLVM:         %{{.+}} = call {{.*}}i32 @_ZNK15InstanceFunctorclEii(ptr {{.*}} %{{.+}}, i32 {{.*}}701, i32 {{.*}}702)
