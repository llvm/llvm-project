// RUN: %check_clang_tidy -std=c++11-or-later %s bugprone-unique-ptr-non-virtual-destructor %t
#include <memory>
#include <utility>

struct Base {};
struct Derived : Base {};
struct Indirect : Derived {};

void sink(std::unique_ptr<Base>);

std::unique_ptr<Base> returned() {
  return std::make_unique<Derived>();
  // CHECK-MESSAGES: :[[@LINE-1]]:10: warning: 'Derived' may be deleted through a pointer to 'Base', which has a non-virtual destructor [bugprone-unique-ptr-non-virtual-destructor]
  // CHECK-MESSAGES: :[[@LINE-9]]:8: note: 'Base' declared here
}

void conversions(std::unique_ptr<Derived> Ptr) {
  std::unique_ptr<Base> Converted = std::make_unique<Derived>();
  // CHECK-MESSAGES: :[[@LINE-1]]:37: warning: 'Derived' may be deleted
  std::unique_ptr<Base> Direct(std::make_unique<Indirect>());
  // CHECK-MESSAGES: :[[@LINE-1]]:32: warning: 'Indirect' may be deleted
  std::unique_ptr<const Base> Const = std::make_unique<Derived>();
  // CHECK-MESSAGES: :[[@LINE-1]]:39: warning: 'Derived' may be deleted
  sink(std::make_unique<Derived>());
  // CHECK-MESSAGES: :[[@LINE-1]]:8: warning: 'Derived' may be deleted
  Converted = std::move(Ptr);
  // CHECK-MESSAGES: :[[@LINE-1]]:15: warning: 'Derived' may be deleted
}

void rawPointers(Derived *Raw, Base *RawBase, std::unique_ptr<Base> *Outer) {
  std::unique_ptr<Base> Ptr(new Derived);
  // CHECK-MESSAGES: :[[@LINE-1]]:29: warning: 'Derived' may be deleted
  std::unique_ptr<const Base> Const{Raw};
  // CHECK-MESSAGES: :[[@LINE-1]]:37: warning: 'Derived' may be deleted
  Ptr.reset(new Indirect);
  // CHECK-MESSAGES: :[[@LINE-1]]:13: warning: 'Indirect' may be deleted
  Outer->reset(Raw);
  // CHECK-MESSAGES: :[[@LINE-1]]:16: warning: 'Derived' may be deleted

  std::unique_ptr<Base> Same(new Base);
  Same.reset(RawBase);
  Same.reset(nullptr);
  Same.reset();
}

using BaseHandle = std::unique_ptr<Base>;
using DerivedHandle = std::unique_ptr<Derived>;

void aliases(DerivedHandle Ptr, DerivedHandle Other) {
  BaseHandle Converted = std::move(Ptr);
  // CHECK-MESSAGES: :[[@LINE-1]]:26: warning: 'Derived' may be deleted
  Converted = static_cast<DerivedHandle &&>(Other);
  // CHECK-MESSAGES: :[[@LINE-1]]:15: warning: 'Derived' may be deleted
}

template <typename T>
std::unique_ptr<Base> inTemplate() {
  return std::make_unique<T>();
  // CHECK-MESSAGES: :[[@LINE-1]]:10: warning: 'Derived' may be deleted
}
template std::unique_ptr<Base> inTemplate<Derived>();
template std::unique_ptr<Base> inTemplate<Base>();

void sameClass() {
  std::unique_ptr<Base> Ptr = std::make_unique<Base>();
  std::unique_ptr<const Base> Const = std::make_unique<Base>();
}

struct VirtualBase {
  virtual ~VirtualBase();
};
struct InheritsVirtual : VirtualBase {};
struct VirtualDerived : InheritsVirtual {};

void virtualDestructor() {
  std::unique_ptr<VirtualBase> Ptr = std::make_unique<VirtualDerived>();
  std::unique_ptr<InheritsVirtual> Implicit = std::make_unique<VirtualDerived>();
  Ptr.reset(new VirtualDerived);
}

struct VirtualOnlyInDerived : Base {
  virtual ~VirtualOnlyInDerived();
};

void virtualOnlyInDerived() {
  std::unique_ptr<Base> Ptr = std::make_unique<VirtualOnlyInDerived>();
  // CHECK-MESSAGES: :[[@LINE-1]]:31: warning: 'VirtualOnlyInDerived' may be deleted
}

struct Deleter {
  Deleter();
  template <typename T> Deleter(std::default_delete<T>);
  void operator()(Base *) const;
};

void customDeleter() {
  std::unique_ptr<Base, Deleter> Ptr = std::make_unique<Derived>();
  Ptr.reset(new Derived);
}

void sharedPtr() {
  std::shared_ptr<Base> Ptr(new Derived);
}
