// REQUIRES: asserts, object-wrapped-module

// Debug info for declarations that refer to members of a class that is still
// being defined is emitted once that class is complete.

// RUN: %clang_cc1 -triple %itanium_abi_triple -std=c++20 -x c++-header \
// RUN:   -emit-pch -fmodule-format=obj -o %t.pch %s \
// RUN:   -mllvm -debug-only=pchcontainer &>%t-pch.ll
// RUN: cat %t-pch.ll | FileCheck %s
// RUN: cat %t-pch.ll | FileCheck %s --check-prefix=NONULL

// RUN: %if x86-registered-target %{ %clang_cc1 -triple x86_64-pc-windows-msvc \
// RUN:   -std=c++20 -x c++-header -emit-pch -fmodule-format=obj -o %t-ms.pch %s \
// RUN:   -mllvm -debug-only=pchcontainer &>%t-ms-pch.ll %}
// RUN: %if x86-registered-target %{ cat %t-ms-pch.ll | FileCheck %s %}
// RUN: %if x86-registered-target %{ cat %t-ms-pch.ll | FileCheck %s --check-prefix=NONULL %}

template <typename C, void (C::*F)()> struct MemFn {};
template <typename C, int C::*M> struct MemData {};
template <auto V> struct Value {};
template <auto V> constexpr int fnValue() { return 0; }
template <typename T> constexpr int fnType(T) { return 0; }

struct Foo;
struct Wrapper {
  void (Foo::*M)();
};
template <Wrapper W> struct ClassValue {};

struct Base {
  void base();
};

struct Foo : Base {
  void changed();
  virtual void vchanged();
  int field;
  MemFn<Foo, &Foo::changed> fn;
  MemData<Foo, &Foo::field> data;
  Value<&Foo::changed> value;
  Value<static_cast<void (Foo::*)()>(&Base::base)> base;
  ClassValue<Wrapper{&Foo::changed}> wrapped;
  // Function template instantiations are reported as top-level declarations.
  static constexpr int f = fnValue<&Foo::field>();
  // Names MemFn<Foo, &Foo::vchanged> before it is instantiated.
  static constexpr int g = fnType<MemFn<Foo, &Foo::vchanged> *>(nullptr);
  MemFn<Foo, &Foo::vchanged> vfn;
};

struct Outer {
  template <typename T> struct Member {
    T t;
  };
  static constexpr int size = sizeof(Member<int>);
  struct Inner {
    void changed();
    MemFn<Inner, &Inner::changed> fn;
  };
};

// CHECK: !DICompileUnit
// CHECK-DAG: !DICompositeType(tag: DW_TAG_structure_type, name: "MemFn<Foo, &Foo::changed>",{{.*}}elements:{{.*}}templateParams:
// CHECK-DAG: !DICompositeType(tag: DW_TAG_structure_type, name: "MemFn<Foo, &Foo::vchanged>",{{.*}}elements:{{.*}}templateParams:
// CHECK-DAG: !DICompositeType(tag: DW_TAG_structure_type, name: "MemData<Foo, &Foo::field>",{{.*}}elements:{{.*}}templateParams:
// CHECK-DAG: !DICompositeType(tag: DW_TAG_structure_type, name: "Value<&Foo::changed>",{{.*}}elements:{{.*}}templateParams:
// CHECK-DAG: !DICompositeType(tag: DW_TAG_structure_type, name: "Value<&Base::base>",{{.*}}elements:{{.*}}templateParams:
// CHECK-DAG: !DICompositeType(tag: DW_TAG_structure_type, name: "ClassValue<Wrapper{&Foo::changed}>",{{.*}}elements:{{.*}}templateParams:
// CHECK-DAG: !DICompositeType(tag: DW_TAG_structure_type, name: "MemFn<Outer::Inner, &Outer::Inner::changed>",{{.*}}elements:{{.*}}templateParams:
// CHECK-DAG: !DICompositeType(tag: DW_TAG_structure_type, name: "Member<int>",{{.*}}elements:{{.*}}templateParams:
// CHECK: !{!"{{(__CLANG,)?(__)?}}clangast",

// A template argument whose value could not be emitted is printed as null.
// NONULL-NOT: value: null
