//===- CallbackModelRegistry.h - C API callback model registry --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// CallbackModelRegistry lets the C API implement op interfaces with C
// callbacks. Include it only from C API implementation files.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_CAPI_CALLBACKMODELREGISTRY_H
#define MLIR_CAPI_CALLBACKMODELREGISTRY_H

#include "mlir/IR/Dialect.h"
#include "mlir/IR/DialectInterface.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLForwardCompat.h"

#include <type_traits>
#include <utility>

namespace mlir {
namespace detail {
template <typename CallbacksT>
using has_construct_t = decltype(std::declval<CallbacksT>().construct);
template <typename CallbacksT>
using has_destruct_t = decltype(std::declval<CallbacksT>().destruct);
template <typename CallbacksT>
using has_user_data_t = decltype(std::declval<CallbacksT>().userData);
} // namespace detail

/// The callbacks of one attach: runs `construct` on the user data when created
/// and `destruct` when destroyed.
/// `CallbacksT` is a C struct with `construct`, `destruct` and `userData`
/// members; `construct` and `destruct` may be null.
template <typename CallbacksT>
class AttachedCallbacks {
  static_assert(llvm::is_detected<detail::has_construct_t, CallbacksT>::value,
                "CallbacksT must have a `construct` member");
  static_assert(llvm::is_detected<detail::has_destruct_t, CallbacksT>::value,
                "CallbacksT must have a `destruct` member");
  static_assert(llvm::is_detected<detail::has_user_data_t, CallbacksT>::value,
                "CallbacksT must have a `userData` member");

public:
  explicit AttachedCallbacks(const CallbacksT &callbacks)
      : callbacks(callbacks) {
    if (this->callbacks.construct)
      this->callbacks.construct(this->callbacks.userData);
  }

  /// The moved-from object won't run `destruct`, so it runs once per attach.
  AttachedCallbacks(AttachedCallbacks &&other) : callbacks(other.callbacks) {
    other.callbacks.destruct = nullptr;
  }
  AttachedCallbacks(const AttachedCallbacks &) = delete;
  AttachedCallbacks &operator=(const AttachedCallbacks &) = delete;
  AttachedCallbacks &operator=(AttachedCallbacks &&) = delete;

  ~AttachedCallbacks() {
    if (callbacks.destruct)
      callbacks.destruct(callbacks.userData);
  }

  const CallbacksT &get() const { return callbacks; }

private:
  CallbacksT callbacks;
};

/// Stores the C API callbacks of `ModelT`, the callback model of one op
/// interface, for the operations of one dialect. To use it, derive a registry
/// and define the model after it, as the model calls `lookup`:
///
///   class MyCallbackModel;
///
///   class MyCallbackRegistry
///       : public CallbackModelRegistry<MyCallbackRegistry, MyCallbackModel,
///                                      MlirMyOpInterfaceCallbacks> {
///   public:
///     using CallbackModelRegistry::CallbackModelRegistry;
///     MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MyCallbackRegistry)
///   };
///
///   class MyCallbackModel
///       : public MyOpInterface::FallbackModel<MyCallbackModel> {
///   public:
///     int getValue(Operation *op) const {
///       MlirMyOpInterfaceCallbacks callbacks = MyCallbackRegistry::lookup(op);
///       return callbacks.getValue(wrap(op), callbacks.userData);
///     }
///   };
///
///   // In mlirMyOpInterfaceAttachFallbackModel:
///   MyCallbackRegistry::attach(opName, callbacks);
///
template <typename ConcreteT, typename ModelT, typename CallbacksT>
class CallbackModelRegistry : public DialectInterface::Base<ConcreteT> {
public:
  CallbackModelRegistry(Dialect *dialect)
      : DialectInterface::Base<ConcreteT>(dialect) {}

  /// Stores `callbacks` for `opName`, runs `construct` and attaches `ModelT`.
  /// If `opName` already has the interface, fails and runs neither `construct`
  /// nor `destruct`.
  static LogicalResult attach(RegisteredOperationName opName,
                              const CallbacksT &callbacks) {
    static_assert(std::is_trivially_destructible_v<ModelT>,
                  "interface models must be trivially destructible");
    if (opName.hasInterface(ModelT::Interface::getInterfaceID()))
      return failure();

    Dialect &dialect = opName.getDialect();
    ConcreteT *self = dialect.getRegisteredInterface<ConcreteT>();
    if (!self)
      self = &dialect.addInterface<ConcreteT>();

    // `construct` may call `attach`, which could grow the map mid-insertion.
    AttachedCallbacks<CallbacksT> entry(callbacks);
    if (!self->entries.try_emplace(opName, std::move(entry)).second)
      return failure();
    opName.attachInterface<ModelT>();
    return success();
  }

  /// Returns a copy of the operation's callbacks
  static CallbacksT lookup(Operation *op) {
    OperationName opName = op->getName();
    ConcreteT *self = opName.getDialect()->getRegisteredInterface<ConcreteT>();
    assert(self && "no callbacks registered for the dialect");
    auto it = self->entries.find(opName);
    assert(it != self->entries.end() &&
           "no callbacks registered for the operation");
    return it->second.get();
  }

private:
  /// The callbacks of each operation.
  DenseMap<OperationName, AttachedCallbacks<CallbacksT>> entries;
};
} // namespace mlir

#endif // MLIR_CAPI_CALLBACKMODELREGISTRY_H
