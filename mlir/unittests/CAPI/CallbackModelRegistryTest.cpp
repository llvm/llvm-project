//===- CallbackModelRegistryTest.cpp - CallbackModelRegistry tests --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/CAPI/CallbackModelRegistry.h"
#include "mlir/IR/ExtensibleDialect.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "gtest/gtest.h"

#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace mlir;

namespace {
/// The user data of one attach. Like the Python class that the Python bindings
/// pass as user data, it has a function that implements the interface method.
/// It also counts the calls to `construct` and `destruct`.
struct UserData {
  Speculation::Speculatability (*getSpeculatability)(Operation *op);
  int constructed = 0;
  int destructed = 0;
};

/// A callbacks struct shaped like the C API ones.
struct TestCallbacks {
  void (*construct)(void *userData);
  void (*destruct)(void *userData);
  Speculation::Speculatability (*getSpeculatability)(Operation *op,
                                                     void *userData);
  void *userData;
};

class TestCallbackModel;

class TestCallbackRegistry
    : public CallbackModelRegistry<TestCallbackRegistry, TestCallbackModel,
                                   TestCallbacks> {
public:
  using CallbackModelRegistry::CallbackModelRegistry;
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestCallbackRegistry)
};

/// A callback model that calls the callbacks stored for the operation.
class TestCallbackModel
    : public ConditionallySpeculatable::FallbackModel<TestCallbackModel> {
public:
  Speculation::Speculatability getSpeculatability(Operation *op) const {
    TestCallbacks callbacks = TestCallbackRegistry::lookup(op);
    return callbacks.getSpeculatability(op, callbacks.userData);
  }
};

/// A model attached without CallbackModelRegistry, to give an op the
/// interface before the callback model is attached.
class NotSpeculatableModel
    : public ConditionallySpeculatable::FallbackModel<NotSpeculatableModel> {
public:
  Speculation::Speculatability getSpeculatability(Operation *op) const {
    return Speculation::NotSpeculatable;
  }
};
} // namespace

static constexpr StringLiteral kDialectName = "callback_test";

static Speculation::Speculatability speculatable(Operation *) {
  return Speculation::Speculatable;
}

static Speculation::Speculatability recursivelySpeculatable(Operation *) {
  return Speculation::RecursivelySpeculatable;
}

/// Returns callbacks that call into `userData`, as the Python bindings'
/// callbacks call into the Python class.
static TestCallbacks makeCallbacks(UserData &userData) {
  return {
      [](void *userData) { ++static_cast<UserData *>(userData)->constructed; },
      [](void *userData) { ++static_cast<UserData *>(userData)->destructed; },
      [](Operation *op, void *userData) {
        return static_cast<UserData *>(userData)->getSpeculatability(op);
      },
      &userData};
}

/// Loads a dynamic dialect with `numOps` operations named `op<i>`.
static Dialect *loadDialect(MLIRContext &ctx, int numOps) {
  return ctx.getOrLoadDynamicDialect(
      kDialectName, [numOps](DynamicDialect *dialect) {
        for (int i = 0; i < numOps; ++i)
          dialect->registerDynamicOp(DynamicOpDefinition::get(
              "op" + std::to_string(i), dialect,
              [](Operation *) { return success(); },
              [](Operation *) { return success(); }));
      });
}

static RegisteredOperationName getOpName(MLIRContext &ctx, int i) {
  std::optional<RegisteredOperationName> opName =
      RegisteredOperationName::lookup(
          (kDialectName + ".op" + std::to_string(i)).str(), &ctx);
  assert(opName && "operation not registered");
  return *opName;
}

/// Creates an instance of `op<i>` and returns its speculatability.
static Speculation::Speculatability getSpeculatability(MLIRContext &ctx,
                                                       int i) {
  OperationState state(UnknownLoc::get(&ctx), getOpName(ctx, i));
  Operation *op = Operation::create(state);
  Speculation::Speculatability result =
      cast<ConditionallySpeculatable>(op).getSpeculatability();
  op->destroy();
  return result;
}

TEST(CallbackModelRegistryTest, AttachConstructsAndContextDestructs) {
  // More operations than the map's first table holds, so the map grows and
  // moves its entries while the models are attached.
  constexpr int numOps = 100;
  // Odd and even operations get different functions, so each operation has to
  // call into its own user data.
  std::vector<UserData> userData(numOps);
  for (int i = 0; i < numOps; ++i)
    userData[i].getSpeculatability =
        i % 2 ? speculatable : recursivelySpeculatable;
  auto expected = [](int i) {
    return i % 2 ? Speculation::Speculatable
                 : Speculation::RecursivelySpeculatable;
  };

  auto ctx = std::make_unique<MLIRContext>();
  loadDialect(*ctx, numOps);
  for (int i = 0; i < numOps; ++i) {
    EXPECT_TRUE(TestCallbackRegistry::attach(getOpName(*ctx, i),
                                             makeCallbacks(userData[i])));
  }

  for (int i = 0; i < numOps; ++i) {
    EXPECT_EQ(userData[i].constructed, 1) << "op" << i;
    EXPECT_EQ(userData[i].destructed, 0) << "op" << i;
    EXPECT_EQ(getSpeculatability(*ctx, i), expected(i)) << "op" << i;
  }

  ctx.reset();
  for (int i = 0; i < numOps; ++i) {
    EXPECT_EQ(userData[i].constructed, 1) << "op" << i;
    EXPECT_EQ(userData[i].destructed, 1) << "op" << i;
  }
}

TEST(CallbackModelRegistryTest, RefusedAttachRunsNeither) {
  UserData onOtherModel{speculatable}, first{speculatable},
      second{recursivelySpeculatable};

  auto ctx = std::make_unique<MLIRContext>();
  Dialect *dialect = loadDialect(*ctx, 2);

  // Give op0 the interface through another model, so attaching is refused.
  getOpName(*ctx, 0).attachInterface<NotSpeculatableModel>();
  EXPECT_FALSE(TestCallbackRegistry::attach(getOpName(*ctx, 0),
                                            makeCallbacks(onOtherModel)));
  EXPECT_EQ(dialect->getRegisteredInterface<TestCallbackRegistry>(), nullptr);

  // op1 keeps the callbacks of its first attach.
  EXPECT_TRUE(
      TestCallbackRegistry::attach(getOpName(*ctx, 1), makeCallbacks(first)));
  EXPECT_FALSE(
      TestCallbackRegistry::attach(getOpName(*ctx, 1), makeCallbacks(second)));

  EXPECT_EQ(onOtherModel.constructed, 0);
  EXPECT_EQ(first.constructed, 1);
  EXPECT_EQ(second.constructed, 0);
  EXPECT_EQ(getSpeculatability(*ctx, 0), Speculation::NotSpeculatable);
  EXPECT_EQ(getSpeculatability(*ctx, 1), Speculation::Speculatable);

  ctx.reset();
  EXPECT_EQ(onOtherModel.destructed, 0);
  EXPECT_EQ(first.destructed, 1);
  EXPECT_EQ(second.destructed, 0);
}
