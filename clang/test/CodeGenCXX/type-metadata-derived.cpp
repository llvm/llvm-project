// RUN: %clang_cc1 -triple x86_64-unknown-linux -flto -fvisibility=hidden -fwhole-program-vtables -emit-llvm -o - %s | FileCheck %s
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir -triple x86_64-unknown-linux -flto -fvisibility=hidden -fwhole-program-vtables -emit-llvm -o - %s | FileCheck %s %}

// Check that the type.test intrinsic is emitted using the typeid of the class
// type of the object the virtual function is called on, rather than the class
// declaring the virtual function when possible.

// Single inheritance

struct A { virtual int f() { return 0; } };

struct B : A {};
struct C : A { int f() override { return 2; }};

struct D : B {};
struct E : C {};

// CHECK-LABEL: define{{.*}} @_Z19test_call_through_AP1A(
// CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTS1A")
int test_call_through_A(A *a) { return a->f(); }

// CHECK-LABEL: define{{.*}} @_Z19test_call_through_BP1B(
// CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTS1B")
int test_call_through_B(B *b) { return b->f(); }

// CHECK-LABEL: define{{.*}} @_Z19test_call_through_CP1C(
// CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTS1C")
int test_call_through_C(C* c) { return c->f(); }

// CHECK-LABEL: define{{.*}} @_Z19test_call_through_DP1D(
// CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTS1D")
int test_call_through_D(D *d) { return d->f(); }

// CHECK-LABEL: define{{.*}} @_Z19test_call_through_EP1E(
// CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTS1E")
int test_call_through_E(E* e) { return e->f(); }

// CHECK-LABEL: define{{.*}} @_Z21test_call_through_refR1B(
// CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTS1B")
int test_call_through_ref(B &b) { return b.f(); }

// CHECK-LABEL: define{{.*}} @_Z18test_explicit_castP1B(
// CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTS1A")
int test_explicit_cast(B *b) { return static_cast<A *>(b)->f(); }

struct ConstA { virtual int f() const { return 0; } };
struct ConstB : ConstA {};

// CHECK-LABEL: define{{.*}} @_Z16test_vcall_constP6ConstB(
// CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTS6ConstB")
int test_vcall_const(ConstB *cb) { return cb->f(); }

struct OpA { virtual int operator()(); };
struct OpB : OpA {};

// CHECK-LABEL: define{{.*}} @_Z21test_virtual_operatorP3OpB(
// CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTS3OpB")
int test_virtual_operator(OpB *f) { return (*f)(); }


// Multiple inheritance

struct X { virtual ~X(); };
struct MA { virtual int f() { return 0; } };
struct MB { virtual int g() { return 0; } };

struct MC : MA, MB {};
struct MD : MC {};

struct ME : MC { int g() override { return 1; } };
struct MF : X, MC {};

// CHECK-LABEL: define{{.*}} @_Z25call_through_primary_baseP2MC(
// CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTS2MC")
int call_through_primary_base(MC *mc) { return mc->f(); }

// CHECK-LABEL: define{{.*}} @_Z28call_through_nonprimary_baseP2MC(
// CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTS2MB")
int call_through_nonprimary_base(MC *mc) { return mc->g(); }

// CHECK-LABEL: define{{.*}} @_Z28call_through_md_primary_baseP2MD(
// CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTS2MD")
int call_through_md_primary_base(MD *md) { return md->f(); }

// CHECK-LABEL: define{{.*}} @_Z31call_through_md_nonprimary_baseP2MD(
// CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTS2MB")
int call_through_md_nonprimary_base(MD *md) { return md->g(); }

// CHECK-LABEL: define{{.*}} @_Z28call_through_me_primary_baseP2ME(
// CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTS2ME")
int call_through_me_primary_base(ME *me) { return me->f(); }

// CHECK-LABEL: define{{.*}} @_Z31call_through_me_nonprimary_baseP2ME(
// CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTS2ME")
int call_through_me_nonprimary_base(ME *me) { return me->g(); }

// CHECK-LABEL: define{{.*}} @_Z38call_through_intermediate_primary_baseP2MF(
// CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTS2MC")
int call_through_intermediate_primary_base(MF *mf) { return mf->f(); }

struct MG : MA {};
struct MH : MC, MG {};

// CHECK-LABEL: define{{.*}} @_Z26call_repeated_base_primaryP2MH(
// CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTS2MC")
int call_repeated_base_primary(MH *mh) { return static_cast<MC *>(mh)->f(); }

// CHECK-LABEL: define{{.*}} @_Z29call_repeated_base_nonprimaryP2MH(
// CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTS2MG")
int call_repeated_base_nonprimary(MH *mh) { return static_cast<MG *>(mh)->f(); }


// Virtual inheritance

struct VA { virtual int f() { return 0; } };
struct VB : virtual VA {};
struct VC : VB {};

// CHECK-LABEL: define{{.*}} @_Z15call_vbase_funcP2VB(
// CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTS2VA")
int call_vbase_func(VB *vb) { return vb->f(); }

// CHECK-LABEL: define{{.*}} @_Z16call_vbase_func2P2VC(
// CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTS2VA")
int call_vbase_func2(VC *vc) { return vc->f(); }

struct VD : VA {};
struct VE : virtual VD {};
struct VF : VE {};

// CHECK-LABEL: define{{.*}} @_Z23call_vbase_intermediateP2VF(
// CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTS2VD")
int call_vbase_intermediate(VF *vf) { return vf->f(); }
