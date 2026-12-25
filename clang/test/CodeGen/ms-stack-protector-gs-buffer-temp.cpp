// Check which of the stack objects clang materialises itself clang-cl's default
// /GS classifies. cl.exe analyses the objects the source declares, but gives an
// anonymous ABI slot holding a trivial object a frame slot outside the guarded
// region, and so leaves it out.
//
// RUN: %clang_cc1 -triple x86_64-windows-msvc -fms-extensions -O1 \
// RUN:     -disable-llvm-passes -stack-protector 4 -emit-llvm %s -o - \
// RUN:     | FileCheck %s

struct Buf { char b[16]; };
struct SmallBuf { char b[8]; };  // passed in a register, unlike Buf
struct Ctor { char b[16]; Ctor(); };
struct Dtor { char b[16]; ~Dtor(); };
struct CopyCtor { char b[16]; CopyCtor(); CopyCtor(const CopyCtor &); };
struct NoCopy { char b[16]; NoCopy(); NoCopy(NoCopy &&); };

Buf makeBuf();
Ctor makeCtor();
Dtor makeDtor();
void takeBuf(Buf);
void takeCtor(Ctor);
void takeCopyCtor(CopyCtor);
void takeNoCopy(NoCopy);
void use(const void *);

//--- Indirect return slots ----------------------------------------------------

// The slot for a discarded trivial return value is anonymous storage, so it is
// not classified at all.
// CHECK-LABEL: @"?discard_trivial@@YAXXZ"
// CHECK:         alloca %struct.Buf, align 1, !stack-protector ![[NOTBUF:[0-9]+]]
void discard_trivial() { makeBuf(); }

// Once the type needs a constructor or a destructor to run, the slot holds a
// real object and cl.exe covers it.
// CHECK-LABEL: @"?discard_dtor@@YAXXZ"
// CHECK:         alloca %struct.Dtor, align 1, !stack-protector ![[FORCE:[0-9]+]], !stack-protector-layout ![[LARGE:[0-9]+]]
void discard_dtor() { makeDtor(); }

// A temporary the source binds to a reference is a declared object, so it is
// classified even when trivial.
// CHECK-LABEL: @"?bind_trivial@@YAXXZ"
// CHECK:         alloca %struct.Buf, align 1, !stack-protector ![[FORCE]], !stack-protector-layout ![[LARGE]]
void bind_trivial() { const Buf &r = makeBuf(); use(&r); }

// Likewise a declared local, which clang gives to the callee directly.
// CHECK-LABEL: @"?local_from_call@@YAXXZ"
// CHECK:         alloca %struct.Buf, align 1, !stack-protector ![[FORCE]], !stack-protector-layout ![[LARGE]]
void local_from_call() { Buf b = makeBuf(); use(&b); }

//--- Outgoing by-value arguments ----------------------------------------------

// cl.exe builds the copy in the outgoing argument area, which the cookie does
// not reach, so an argument that is a fresh temporary is not classified.
// CHECK-LABEL: @"?pass_temporary@@YAXXZ"
// CHECK:         alloca %struct.Buf, align 1, !stack-protector ![[NOTBUF]]
void pass_temporary() { takeBuf(Buf()); }

// A copy of an existing object is filled by a memcpy from it, and passes such as
// SROA merge the two allocas when the source dies at the call. The copy is
// therefore classified like the source, so that a merge cannot leave the
// caller without a cookie.
// CHECK-LABEL: @"?pass_trivial@@YAXXZ"
// CHECK:         alloca %struct.Buf, align 1, !stack-protector ![[FORCE]], !stack-protector-layout ![[LARGE]]
// CHECK:         alloca %struct.Buf, align 1, !stack-protector ![[FORCE]], !stack-protector-layout ![[LARGE]]
void pass_trivial() { Buf b; takeBuf(b); }

// With a non-trivial type it builds a real object first. It can only then copy
// that into the argument area, and so only then benefits from the guard, if the
// copy is bitwise.
// CHECK-LABEL: @"?pass_ctor@@YAXXZ"
// CHECK:         alloca %struct.Ctor, align 1, !stack-protector ![[FORCE]], !stack-protector-layout ![[LARGE]]
void pass_ctor() { takeCtor(Ctor()); }

// A user-provided copy constructor has to run on the argument area itself.
// CHECK-LABEL: @"?pass_copy_ctor@@YAXXZ"
// CHECK:         alloca %struct.CopyCtor, align 1, !stack-protector ![[NOTBUF]]
void pass_copy_ctor() { takeCopyCtor(CopyCtor()); }

// A deleted copy constructor is no better.
// CHECK-LABEL: @"?pass_no_copy@@YAXXZ"
// CHECK:         alloca %struct.NoCopy, align 1, !stack-protector ![[NOTBUF]]
void pass_no_copy() { takeNoCopy(NoCopy()); }

//--- By-value parameters ------------------------------------------------------

// A by-value parameter passed indirectly lives in the caller's frame, which is
// not this function's to protect, so there is nothing here to classify.
// CHECK-LABEL: @"?param@@YAXUBuf@@@Z"
// CHECK-NOT:     alloca %struct.Buf
// CHECK:         call void @"?use@@YAXPEBX@Z"(ptr {{[^,]*}}%b)
void param(Buf b) { use(&b); }

// A parameter small enough to arrive in registers is spilled by the prologue to
// a slot of this frame's own, which the guard already covers. Nothing has to be
// relocated, but it is still a declared object and still gets classified.
// CHECK-LABEL: @"?param_in_register@@YAXUSmallBuf@@@Z"
// CHECK:         alloca %struct.SmallBuf, align 1, !stack-protector ![[FORCE]], !stack-protector-layout ![[LARGE]]
// CHECK-NOT:     call void @llvm.memcpy
// CHECK:       }
void param_in_register(SmallBuf b) { use(&b); }

// A parameter that is not a GS buffer is left where it is.
// CHECK-LABEL: @"?param_int@@YAXH@Z"
// CHECK:         alloca i32, align 4, !stack-protector ![[NOTBUF]]
void param_int(int n) { use(&n); }

// CHECK-DAG: ![[FORCE]] = !{i32 1}
// CHECK-DAG: ![[LARGE]] = !{!"large"}
// CHECK-DAG: ![[NOTBUF]] = !{i32 2}
