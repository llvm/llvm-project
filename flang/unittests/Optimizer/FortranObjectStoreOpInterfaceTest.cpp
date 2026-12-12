//===- FortranObjectStoreOpInterfaceTest.cpp ------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "gtest/gtest.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "flang/Optimizer/Dialect/CUF/CUFOps.h"
#include "flang/Optimizer/Dialect/FIRDialect.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "flang/Optimizer/OpenACC/Support/RegisterOpenACCExtensions.h"
#include "flang/Optimizer/Support/InitFIR.h"

namespace {

struct FortranObjectStoreOpInterfaceTest : public testing::Test {
  void SetUp() override {
    mlir::DialectRegistry registry;
    fir::registerLLVMFortranObjectStoreExternalModels(registry);
    fir::registerMemRefFortranObjectExternalModels(registry);
    fir::acc::registerOpenACCExtensions(registry);
    context.appendDialectRegistry(registry);
    fir::support::loadDialects(context);
    context.loadDialect<mlir::memref::MemRefDialect>();
    module = mlir::ModuleOp::create(mlir::UnknownLoc::get(&context));
  }

  mlir::Block *addFunc(llvm::StringRef name, mlir::TypeRange inputs) {
    mlir::OpBuilder builder(module->getBodyRegion());
    auto func = mlir::func::FuncOp::create(
        builder, module->getLoc(), name, builder.getFunctionType(inputs, {}));
    return func.addEntryBlock();
  }

  llvm::SmallVector<fir::StoredValue> getStoredValues(mlir::Operation *op) {
    llvm::SmallVector<fir::StoredValue> stored;
    auto iface = mlir::dyn_cast<fir::FortranObjectStoreOpInterface>(op);
    EXPECT_TRUE(iface);
    if (iface)
      iface.getStoredValues(stored);
    return stored;
  }

  mlir::Type i32() { return mlir::IntegerType::get(&context, 32); }
  mlir::Type i1() { return mlir::IntegerType::get(&context, 1); }
  mlir::Type i64() { return mlir::IntegerType::get(&context, 64); }
  mlir::Type llvmPtr() { return mlir::LLVM::LLVMPointerType::get(&context); }
  mlir::Type arrayRef() {
    return fir::ReferenceType::get(fir::SequenceType::get({10}, i32()));
  }
  mlir::Type dynamicArray() {
    return fir::SequenceType::get(
        {fir::SequenceType::getUnknownExtent()}, i32());
  }
  mlir::Type arrayBox() { return fir::BoxType::get(dynamicArray()); }
  mlir::Type allocatableRef() {
    return fir::ReferenceType::get(
        fir::BoxType::get(fir::HeapType::get(dynamicArray())));
  }
  mlir::Type pointerRef() {
    return fir::ReferenceType::get(
        fir::BoxType::get(fir::PointerType::get(dynamicArray())));
  }
  mlir::Type record() {
    auto recTy = fir::RecordType::get(&context, "t");
    if (!recTy.isFinalized())
      recTy.finalize({}, {{"c", i32()}});
    return recTy;
  }
  mlir::Type recordRef() { return fir::ReferenceType::get(record()); }

  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> module;
};

void expectStored(const fir::StoredValue &stored, fir::StoredSourceKind kind,
    mlir::OpOperand *operand, mlir::OpOperand *destination) {
  EXPECT_EQ(stored.source.kind, kind);
  EXPECT_EQ(stored.source.operand, operand);
  EXPECT_FALSE(stored.source.symbol);
  ASSERT_EQ(stored.locations.size(), 1u);
  EXPECT_EQ(stored.locations[0].destination, destination);
}

TEST_F(FortranObjectStoreOpInterfaceTest, Store) {
  // fir.store writes the value of %v through %p.
  //
  //   fir.store %v to %p : !fir.ref<i32>
  //   {Operand, %v} -> {%p}
  mlir::Block *entry =
      addFunc("store", {i32(), fir::ReferenceType::get(i32())});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  auto store = fir::StoreOp::create(
      builder, module->getLoc(), entry->getArgument(0), entry->getArgument(1));

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(store);
  ASSERT_EQ(stored.size(), 1u);
  expectStored(stored[0], fir::StoredSourceKind::Operand,
      &store.getValueMutable(), &store.getMemrefMutable());
}

TEST_F(FortranObjectStoreOpInterfaceTest, Copy) {
  // fir.copy writes the contents of %x through %y, not the address %x.
  //
  //   fir.copy %x to %y : !fir.ref<!fir.array<10xi32>>,
  //                       !fir.ref<!fir.array<10xi32>>
  //   {Operand | Contents, %x} -> {%y}
  mlir::Block *entry = addFunc("copy", {arrayRef(), arrayRef()});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  auto copy = fir::CopyOp::create(
      builder, module->getLoc(), entry->getArgument(0), entry->getArgument(1));

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(copy);
  ASSERT_EQ(stored.size(), 1u);
  expectStored(stored[0],
      fir::StoredSourceKind::Operand | fir::StoredSourceKind::Contents,
      &copy.getSourceMutable(), &copy.getDestinationMutable());
}

TEST_F(FortranObjectStoreOpInterfaceTest, AssignValue) {
  // A right-hand side that is not a variable is stored as a value.
  //
  //   hlfir.assign %v to %y : i32, !fir.ref<i32>
  //   {Operand, %v} -> {%y}
  mlir::Block *entry =
      addFunc("assign_value", {i32(), fir::ReferenceType::get(i32())});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  auto assign = hlfir::AssignOp::create(
      builder, module->getLoc(), entry->getArgument(0), entry->getArgument(1));

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(assign);
  ASSERT_EQ(stored.size(), 1u);
  expectStored(stored[0], fir::StoredSourceKind::Operand,
      &assign.getRhsMutable(), &assign.getLhsMutable());
}

TEST_F(FortranObjectStoreOpInterfaceTest, AssignVariable) {
  // The contents of a variable on the right-hand side are stored, not its
  // address.
  //
  //   hlfir.assign %x to %y : !fir.ref<!fir.array<10xi32>>,
  //                           !fir.ref<!fir.array<10xi32>>
  //   {Operand | Contents, %x} -> {%y}
  mlir::Block *entry = addFunc("assign_variable", {arrayRef(), arrayRef()});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  auto assign = hlfir::AssignOp::create(
      builder, module->getLoc(), entry->getArgument(0), entry->getArgument(1));

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(assign);
  ASSERT_EQ(stored.size(), 1u);
  expectStored(stored[0],
      fir::StoredSourceKind::Operand | fir::StoredSourceKind::Contents,
      &assign.getRhsMutable(), &assign.getLhsMutable());
}

TEST_F(FortranObjectStoreOpInterfaceTest, AssignExpr) {
  // An expression has no address: its value is stored.
  //
  //   %e = hlfir.as_expr %x : (!fir.ref<!fir.array<10xi32>>)
  //                           -> !hlfir.expr<10xi32>
  //   hlfir.assign %e to %y : !hlfir.expr<10xi32>, !fir.ref<!fir.array<10xi32>>
  //   {Operand, %e} -> {%y}
  mlir::Block *entry = addFunc("assign_expr", {arrayRef(), arrayRef()});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  auto expr =
      hlfir::AsExprOp::create(builder, module->getLoc(), entry->getArgument(0));
  auto assign = hlfir::AssignOp::create(
      builder, module->getLoc(), expr.getResult(), entry->getArgument(1));

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(assign);
  ASSERT_EQ(stored.size(), 1u);
  expectStored(stored[0], fir::StoredSourceKind::Operand,
      &assign.getRhsMutable(), &assign.getLhsMutable());
}

TEST_F(FortranObjectStoreOpInterfaceTest, AssignRealloc) {
  // An assignment to an allocatable may also store the address of new data
  // into its descriptor. The assignment allocates that data, so it cannot
  // name the source.
  //
  //   hlfir.assign %x to %a realloc
  //       : !fir.box<!fir.array<?xi32>>,
  //         !fir.ref<!fir.box<!fir.heap<!fir.array<?xi32>>>>
  //   {Operand | Contents, %x} -> {%a}
  //   {Unknown} -> {%a}
  mlir::Block *entry =
      addFunc("assign_realloc", {arrayBox(), allocatableRef()});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  auto assign = hlfir::AssignOp::create(builder, module->getLoc(),
      entry->getArgument(0), entry->getArgument(1), /*realloc=*/true);

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(assign);
  ASSERT_EQ(stored.size(), 2u);
  expectStored(stored[0],
      fir::StoredSourceKind::Operand | fir::StoredSourceKind::Contents,
      &assign.getRhsMutable(), &assign.getLhsMutable());
  expectStored(stored[1], fir::StoredSourceKind::Unknown, nullptr,
      &assign.getLhsMutable());
}

TEST_F(FortranObjectStoreOpInterfaceTest, AssignDerivedType) {
  // A derived type assignment may also store the addresses of the new data
  // of allocatable components. It may call a final subroutine or a defined
  // assignment, which may store anything that it can reach from either side,
  // or anything else, anywhere.
  //
  //   hlfir.assign %x to %y : !fir.ref<!fir.type<t{c:i32}>>,
  //                           !fir.ref<!fir.type<t{c:i32}>>
  //   {Operand | Contents, %x} -> {%y}
  //   {Unknown} -> {%y}
  //   {Operand, %x} -> {unknown place}
  //   {Operand | Contents, %x} -> {unknown place}
  //   {Operand, %y} -> {unknown place}
  //   {Operand | Contents, %y} -> {unknown place}
  //   {Unknown} -> {unknown place}
  mlir::Block *entry =
      addFunc("assign_derived_type", {recordRef(), recordRef()});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  auto assign = hlfir::AssignOp::create(
      builder, module->getLoc(), entry->getArgument(0), entry->getArgument(1));

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(assign);
  ASSERT_EQ(stored.size(), 7u);
  mlir::OpOperand *rhs = &assign.getRhsMutable();
  mlir::OpOperand *lhs = &assign.getLhsMutable();
  fir::StoredSourceKind contents =
      fir::StoredSourceKind::Operand | fir::StoredSourceKind::Contents;
  expectStored(stored[0], contents, rhs, lhs);
  expectStored(stored[1], fir::StoredSourceKind::Unknown, nullptr, lhs);
  expectStored(stored[2], fir::StoredSourceKind::Operand, rhs, nullptr);
  expectStored(stored[3], contents, rhs, nullptr);
  expectStored(stored[4], fir::StoredSourceKind::Operand, lhs, nullptr);
  expectStored(stored[5], contents, lhs, nullptr);
  expectStored(stored[6], fir::StoredSourceKind::Unknown, nullptr, nullptr);
}

TEST_F(FortranObjectStoreOpInterfaceTest, AssignDerivedTypeToTemporary) {
  // An assignment to a temporary calls no final subroutine and no defined
  // assignment.
  //
  //   hlfir.assign %x to %y temporary_lhs : !fir.ref<!fir.type<t{c:i32}>>,
  //                                         !fir.ref<!fir.type<t{c:i32}>>
  //   {Operand | Contents, %x} -> {%y}
  //   {Unknown} -> {%y}
  mlir::Block *entry =
      addFunc("assign_derived_type_to_temporary", {recordRef(), recordRef()});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  auto assign = hlfir::AssignOp::create(builder, module->getLoc(),
      entry->getArgument(0), entry->getArgument(1), /*realloc=*/false,
      /*keep_lhs_length_if_realloc=*/false, /*temporary_lhs=*/true);

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(assign);
  ASSERT_EQ(stored.size(), 2u);
  expectStored(stored[0],
      fir::StoredSourceKind::Operand | fir::StoredSourceKind::Contents,
      &assign.getRhsMutable(), &assign.getLhsMutable());
  expectStored(stored[1], fir::StoredSourceKind::Unknown, nullptr,
      &assign.getLhsMutable());
}

TEST_F(FortranObjectStoreOpInterfaceTest, AssignUnlimitedPolymorphic) {
  // The dynamic type of an unlimited polymorphic entity may have allocatable
  // components.
  //
  //   hlfir.assign %x to %y temporary_lhs : !fir.class<none>, !fir.class<none>
  //   {Operand | Contents, %x} -> {%y}
  //   {Unknown} -> {%y}
  mlir::Type classNone = fir::ClassType::get(mlir::NoneType::get(&context));
  mlir::Block *entry = addFunc("assign_unlimited", {classNone, classNone});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  auto assign = hlfir::AssignOp::create(builder, module->getLoc(),
      entry->getArgument(0), entry->getArgument(1), /*realloc=*/false,
      /*keep_lhs_length_if_realloc=*/false, /*temporary_lhs=*/true);

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(assign);
  ASSERT_EQ(stored.size(), 2u);
  expectStored(stored[0],
      fir::StoredSourceKind::Operand | fir::StoredSourceKind::Contents,
      &assign.getRhsMutable(), &assign.getLhsMutable());
  expectStored(stored[1], fir::StoredSourceKind::Unknown, nullptr,
      &assign.getLhsMutable());
}

TEST_F(FortranObjectStoreOpInterfaceTest, AssignDescriptorInMemory) {
  // The data of an allocatable on the right-hand side is two dereferences of
  // the address of its descriptor, so its source is unknown.
  //
  //   hlfir.assign %a to %y : !fir.ref<!fir.box<!fir.heap<!fir.array<?xi32>>>>,
  //                           !fir.box<!fir.array<?xi32>>
  //   {Unknown} -> {%y}
  mlir::Block *entry =
      addFunc("assign_descriptor_in_memory", {allocatableRef(), arrayBox()});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  auto assign = hlfir::AssignOp::create(
      builder, module->getLoc(), entry->getArgument(0), entry->getArgument(1));

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(assign);
  ASSERT_EQ(stored.size(), 1u);
  expectStored(stored[0], fir::StoredSourceKind::Unknown, nullptr,
      &assign.getLhsMutable());
}

TEST_F(FortranObjectStoreOpInterfaceTest, SaveResult) {
  // fir.save_result stores the value of a function result.
  //
  //   fir.save_result %v to %p : !fir.box<!fir.heap<i32>>,
  //                              !fir.ref<!fir.box<!fir.heap<i32>>>
  //   {Operand, %v} -> {%p}
  mlir::Type boxTy = fir::BoxType::get(fir::HeapType::get(i32()));
  mlir::Block *entry =
      addFunc("save_result", {boxTy, fir::ReferenceType::get(boxTy)});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  auto save = fir::SaveResultOp::create(builder, module->getLoc(),
      entry->getArgument(0), entry->getArgument(1), /*shape=*/mlir::Value{},
      /*typeparams=*/mlir::ValueRange{});

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(save);
  ASSERT_EQ(stored.size(), 1u);
  expectStored(stored[0], fir::StoredSourceKind::Operand,
      &save.getValueMutable(), &save.getMemrefMutable());
}

TEST_F(FortranObjectStoreOpInterfaceTest, CharConvert) {
  // fir.char_convert stores characters converted from the contents of %x.
  //
  //   fir.char_convert %x for %n to %y : !fir.ref<!fir.char<1,?>>, i32,
  //                                      !fir.ref<!fir.char<2,?>>
  //   {Operand | Contents, %x} -> {%y}
  mlir::Type from = fir::ReferenceType::get(
      fir::CharacterType::getUnknownLen(&context, /*kind=*/1));
  mlir::Type to = fir::ReferenceType::get(
      fir::CharacterType::getUnknownLen(&context, /*kind=*/2));
  mlir::Block *entry = addFunc("char_convert", {from, i32(), to});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  auto convert = fir::CharConvertOp::create(builder, module->getLoc(),
      entry->getArgument(0), entry->getArgument(1), entry->getArgument(2));

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(convert);
  ASSERT_EQ(stored.size(), 1u);
  expectStored(stored[0],
      fir::StoredSourceKind::Operand | fir::StoredSourceKind::Contents,
      &convert.getFromMutable(), &convert.getToMutable());
}

TEST_F(FortranObjectStoreOpInterfaceTest, CopyIn) {
  // A copy stores the data of %x into a temporary that hlfir.copy_in
  // allocates, and the descriptor of the temporary into %t.
  //
  //   hlfir.copy_in %x to %t
  //       : (!fir.box<!fir.array<?xi32>>,
  //          !fir.ref<!fir.box<!fir.heap<!fir.array<?xi32>>>>)
  //         -> (!fir.box<!fir.array<?xi32>>, i1, i1)
  //   {Operand | Contents, %x} -> {%t}
  //   {Unknown} -> {%t}
  mlir::Block *entry = addFunc("copy_in", {arrayBox(), allocatableRef()});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  auto copyIn = hlfir::CopyInOp::create(builder, module->getLoc(),
      entry->getArgument(0), entry->getArgument(1),
      /*var_is_present=*/mlir::Value{});

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(copyIn);
  ASSERT_EQ(stored.size(), 2u);
  expectStored(stored[0],
      fir::StoredSourceKind::Operand | fir::StoredSourceKind::Contents,
      &copyIn.getVarMutable(), &copyIn.getTempBoxMutable());
  expectStored(stored[1], fir::StoredSourceKind::Unknown, nullptr,
      &copyIn.getTempBoxMutable());
}

TEST_F(FortranObjectStoreOpInterfaceTest, CopyOut) {
  // The copy back stores the data of the temporary, which is two
  // dereferences of %t. Without a variable, hlfir.copy_out stores nothing.
  //
  //   hlfir.copy_out %t, %copied, %free to %x
  //       : (!fir.ref<!fir.box<!fir.heap<!fir.array<?xi32>>>>, i1, i1,
  //          !fir.box<!fir.array<?xi32>>) -> ()
  //   {Unknown} -> {%x}
  //   hlfir.copy_out %t, %copied, %free
  //       : (!fir.ref<!fir.box<!fir.heap<!fir.array<?xi32>>>>, i1, i1) -> ()
  mlir::Block *entry =
      addFunc("copy_out", {allocatableRef(), i1(), i1(), arrayBox()});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  auto copyOut =
      hlfir::CopyOutOp::create(builder, module->getLoc(), entry->getArgument(0),
          entry->getArgument(1), entry->getArgument(2), entry->getArgument(3));
  auto freeOnly = hlfir::CopyOutOp::create(builder, module->getLoc(),
      entry->getArgument(0), entry->getArgument(1), entry->getArgument(2),
      /*var=*/mlir::Value{});

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(copyOut);
  ASSERT_EQ(stored.size(), 1u);
  expectStored(stored[0], fir::StoredSourceKind::Unknown, nullptr,
      &copyOut.getVarMutable()[0]);
  EXPECT_TRUE(getStoredValues(freeOnly).empty());
}

TEST_F(FortranObjectStoreOpInterfaceTest, DataTransferConstant) {
  // A constant source is stored as a value.
  //
  //   %c = arith.constant 1 : i32
  //   cuf.data_transfer %c to %p transfer_kind(host_device) : i32,
  //                                                          !fir.ref<i32>
  //   {Operand, %c} -> {%p}
  mlir::Block *entry =
      addFunc("data_transfer_constant", {fir::ReferenceType::get(i32())});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  auto constant = mlir::arith::ConstantOp::create(
      builder, module->getLoc(), builder.getI32IntegerAttr(1));
  auto transfer = cuf::DataTransferOp::create(builder, module->getLoc(),
      constant, entry->getArgument(0), /*shape=*/mlir::Value{},
      cuf::DataTransferKindAttr::get(
          &context, cuf::DataTransferKind::HostDevice));

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(transfer);
  ASSERT_EQ(stored.size(), 1u);
  expectStored(stored[0], fir::StoredSourceKind::Operand,
      &transfer.getSrcMutable(), &transfer.getDstMutable());
}

TEST_F(FortranObjectStoreOpInterfaceTest, DataTransferToDescriptorValue) {
  // The transfer stores the contents of %x. It may also allocate the data of
  // the descriptor that %b holds, which is in memory that no operand
  // identifies.
  //
  //   cuf.data_transfer %x to %b transfer_kind(host_device)
  //       : !fir.ref<!fir.array<10xi32>>, !fir.box<!fir.array<?xi32>>
  //   {Operand | Contents, %x} -> {%b}
  //   {Unknown} -> {unknown place}
  mlir::Block *entry =
      addFunc("data_transfer_to_descriptor_value", {arrayRef(), arrayBox()});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  auto transfer = cuf::DataTransferOp::create(builder, module->getLoc(),
      entry->getArgument(0), entry->getArgument(1), /*shape=*/mlir::Value{},
      cuf::DataTransferKindAttr::get(
          &context, cuf::DataTransferKind::HostDevice));

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(transfer);
  ASSERT_EQ(stored.size(), 2u);
  expectStored(stored[0],
      fir::StoredSourceKind::Operand | fir::StoredSourceKind::Contents,
      &transfer.getSrcMutable(), &transfer.getDstMutable());
  expectStored(stored[1], fir::StoredSourceKind::Unknown, nullptr, nullptr);
}

TEST_F(FortranObjectStoreOpInterfaceTest, DataTransferDerivedType) {
  // A transfer of a derived type may also store the addresses of the new
  // data of allocatable components.
  //
  //   cuf.data_transfer %b to %r transfer_kind(host_device)
  //       : !fir.box<!fir.type<t{c:i32}>>, !fir.ref<!fir.type<t{c:i32}>>
  //   {Operand | Contents, %b} -> {%r}
  //   {Unknown} -> {%r}
  mlir::Block *entry = addFunc(
      "data_transfer_derived_type", {fir::BoxType::get(record()), recordRef()});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  auto transfer = cuf::DataTransferOp::create(builder, module->getLoc(),
      entry->getArgument(0), entry->getArgument(1), /*shape=*/mlir::Value{},
      cuf::DataTransferKindAttr::get(
          &context, cuf::DataTransferKind::HostDevice));

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(transfer);
  ASSERT_EQ(stored.size(), 2u);
  expectStored(stored[0],
      fir::StoredSourceKind::Operand | fir::StoredSourceKind::Contents,
      &transfer.getSrcMutable(), &transfer.getDstMutable());
  expectStored(stored[1], fir::StoredSourceKind::Unknown, nullptr,
      &transfer.getDstMutable());
}

TEST_F(FortranObjectStoreOpInterfaceTest, DataTransferDescriptorsInMemory) {
  // The data of %a is two dereferences of %a, so its source is unknown. The
  // transfer may also allocate the data of the descriptor at %d.
  //
  //   cuf.data_transfer %a to %d transfer_kind(device_device)
  //       : !fir.ref<!fir.box<!fir.heap<!fir.array<?xi32>>>>,
  //         !fir.ref<!fir.box<!fir.heap<!fir.array<?xi32>>>>
  //   {Unknown} -> {%d}
  //   {Unknown} -> {%d}
  mlir::Block *entry = addFunc("data_transfer_descriptors_in_memory",
      {allocatableRef(), allocatableRef()});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  auto transfer = cuf::DataTransferOp::create(builder, module->getLoc(),
      entry->getArgument(0), entry->getArgument(1), /*shape=*/mlir::Value{},
      cuf::DataTransferKindAttr::get(
          &context, cuf::DataTransferKind::DeviceDevice));

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(transfer);
  ASSERT_EQ(stored.size(), 2u);
  expectStored(stored[0], fir::StoredSourceKind::Unknown, nullptr,
      &transfer.getDstMutable());
  expectStored(stored[1], fir::StoredSourceKind::Unknown, nullptr,
      &transfer.getDstMutable());
}

TEST_F(FortranObjectStoreOpInterfaceTest, LLVMMemmove) {
  // llvm.intr.memmove writes the contents of %src through %dst, not the
  // address %src.
  //
  //   "llvm.intr.memmove"(%dst, %src, %len) <{isVolatile = false}>
  //       : (!llvm.ptr, !llvm.ptr, i64) -> ()
  //   {Operand | Contents, %src} -> {%dst}
  mlir::Block *entry = addFunc("llvm_memmove", {llvmPtr(), llvmPtr(), i64()});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  auto copy = mlir::LLVM::MemmoveOp::create(builder, module->getLoc(),
      entry->getArgument(0), entry->getArgument(1), entry->getArgument(2),
      /*isVolatile=*/false);

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(copy);
  ASSERT_EQ(stored.size(), 1u);
  expectStored(stored[0],
      fir::StoredSourceKind::Operand | fir::StoredSourceKind::Contents,
      &copy.getSrcMutable(), &copy.getDstMutable());
}

TEST_F(FortranObjectStoreOpInterfaceTest, MemRefStore) {
  // memref.store writes the value of %v into %m.
  //
  //   memref.store %v, %m[] : memref<i32>
  //   {Operand, %v} -> {%m}
  mlir::Block *entry =
      addFunc("memref_store", {i32(), mlir::MemRefType::get({}, i32())});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  auto store = mlir::memref::StoreOp::create(
      builder, module->getLoc(), entry->getArgument(0), entry->getArgument(1));

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(store);
  ASSERT_EQ(stored.size(), 1u);
  expectStored(stored[0], fir::StoredSourceKind::Operand,
      &store.getValueMutable(), &store.getMemrefMutable());
}

TEST_F(FortranObjectStoreOpInterfaceTest, MemRefLoad) {
  // memref.load reads its result from the memory at %m, and stores nothing.
  //
  //   %v = memref.load %m[] : memref<i32>
  mlir::Block *entry =
      addFunc("memref_load", {mlir::MemRefType::get({}, i32())});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  auto load = mlir::memref::LoadOp::create(
      builder, module->getLoc(), entry->getArgument(0), mlir::ValueRange{});

  auto iface =
      mlir::dyn_cast<fir::FortranObjectLoadOpInterface>(load.getOperation());
  ASSERT_TRUE(iface);
  EXPECT_EQ(iface.getLoadSource(load->getOpResult(0)), entry->getArgument(0));
  EXPECT_FALSE(
      mlir::isa<fir::FortranObjectStoreOpInterface>(load.getOperation()));
}

TEST_F(FortranObjectStoreOpInterfaceTest, ReductionCombine) {
  // acc.reduction_combine writes into %dest a value computed from the
  // contents of %src and %dest.
  //
  //   acc.reduction_combine %src into %dest <add> : memref<i32>
  //   {Operand | Contents, %src} -> {%dest}
  //   {Operand | Contents, %dest} -> {%dest}
  mlir::Type memrefTy = mlir::MemRefType::get({}, i32());
  mlir::Block *entry = addFunc("reduction_combine",
      {memrefTy, memrefTy, allocatableRef(), allocatableRef()});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  mlir::Location loc = module->getLoc();
  auto combine = mlir::acc::ReductionCombineOp::create(builder, loc,
      /*destMemref=*/entry->getArgument(1),
      /*srcMemref=*/entry->getArgument(0),
      mlir::acc::ReductionOperator::AccAdd);

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(combine);
  ASSERT_EQ(stored.size(), 2u);
  expectStored(stored[0],
      fir::StoredSourceKind::Operand | fir::StoredSourceKind::Contents,
      &combine.getSrcMemrefMutable(), &combine.getDestMemrefMutable());
  expectStored(stored[1],
      fir::StoredSourceKind::Operand | fir::StoredSourceKind::Contents,
      &combine.getDestMemrefMutable(), &combine.getDestMemrefMutable());

  // The data of a descriptor in memory is two dereferences of its address.
  //
  //   acc.reduction_combine %srcBox into %destBox <add>
  //       : !fir.ref<!fir.box<!fir.heap<!fir.array<?xi32>>>>
  //   {Unknown} -> {%destBox}
  //   {Unknown} -> {%destBox}
  auto boxCombine = mlir::acc::ReductionCombineOp::create(builder, loc,
      /*destMemref=*/entry->getArgument(3),
      /*srcMemref=*/entry->getArgument(2),
      mlir::acc::ReductionOperator::AccAdd);
  stored = getStoredValues(boxCombine);
  ASSERT_EQ(stored.size(), 2u);
  for (const fir::StoredValue &value : stored)
    expectStored(value, fir::StoredSourceKind::Unknown, nullptr,
        &boxCombine.getDestMemrefMutable());
}

TEST_F(FortranObjectStoreOpInterfaceTest, AccCopyin) {
  // acc.copyin copies the data of %x into the device copy that it returns,
  // which no operand names. It does not store the address %x.
  //
  //   %dev = acc.copyin varPtr(%x : !fir.ref<i32>) -> !fir.ref<i32>
  //   {Operand | Contents, %x} -> {unknown place}
  mlir::Block *entry =
      addFunc("acc_copyin", {fir::ReferenceType::get(i32()), allocatableRef()});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  mlir::Location loc = module->getLoc();
  auto copyin = mlir::acc::CopyinOp::create(builder, loc, entry->getArgument(0),
      /*structured=*/true, /*implicit=*/false);

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(copyin);
  ASSERT_EQ(stored.size(), 1u);
  expectStored(stored[0],
      fir::StoredSourceKind::Operand | fir::StoredSourceKind::Contents,
      &copyin.getVarMutable(), nullptr);

  // The data of a descriptor in memory is two dereferences of its address.
  //
  //   %devA = acc.copyin
  //       varPtr(%a : !fir.ref<!fir.box<!fir.heap<!fir.array<?xi32>>>>)
  //       -> !fir.ref<!fir.box<!fir.heap<!fir.array<?xi32>>>>
  //   {Unknown} -> {unknown place}
  auto boxCopyin = mlir::acc::CopyinOp::create(builder, loc,
      entry->getArgument(1), /*structured=*/true, /*implicit=*/false);
  stored = getStoredValues(boxCopyin);
  ASSERT_EQ(stored.size(), 1u);
  expectStored(stored[0], fir::StoredSourceKind::Unknown, nullptr, nullptr);
}

TEST_F(FortranObjectStoreOpInterfaceTest, AccAttachAndCreate) {
  // The device copy of the pointer %p that acc.attach returns receives the
  // device address of the target of %p, computed from the contents of %p.
  // The device copy that acc.create returns receives no data of %x.
  //
  //   %devP = acc.attach
  //       varPtr(%p : !fir.ref<!fir.box<!fir.ptr<!fir.array<?xi32>>>>)
  //       -> !fir.ref<!fir.box<!fir.ptr<!fir.array<?xi32>>>>
  //   {Operand | Contents, %p} -> {unknown place}
  //   %dev = acc.create varPtr(%x : !fir.ref<i32>) -> !fir.ref<i32>
  //   {Unknown} -> {unknown place}
  mlir::Block *entry = addFunc(
      "acc_attach_create", {pointerRef(), fir::ReferenceType::get(i32())});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  mlir::Location loc = module->getLoc();
  auto attach = mlir::acc::AttachOp::create(builder, loc, entry->getArgument(0),
      /*structured=*/true, /*implicit=*/false);
  auto create = mlir::acc::CreateOp::create(builder, loc, entry->getArgument(1),
      /*structured=*/true, /*implicit=*/false);

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(attach);
  ASSERT_EQ(stored.size(), 1u);
  expectStored(stored[0],
      fir::StoredSourceKind::Operand | fir::StoredSourceKind::Contents,
      &attach.getVarMutable(), nullptr);

  stored = getStoredValues(create);
  ASSERT_EQ(stored.size(), 1u);
  expectStored(stored[0], fir::StoredSourceKind::Unknown, nullptr, nullptr);
}

TEST_F(FortranObjectStoreOpInterfaceTest, AccPresentAndCache) {
  // acc.present only finds the device copy of %x, and acc.cache declares no
  // memory effect. Neither stores anything.
  //
  //   %dev = acc.present varPtr(%x : !fir.ref<i32>) -> !fir.ref<i32>
  //   %cached = acc.cache varPtr(%x : !fir.ref<i32>) -> !fir.ref<i32>
  mlir::Block *entry =
      addFunc("acc_present_cache", {fir::ReferenceType::get(i32())});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  mlir::Location loc = module->getLoc();
  auto present = mlir::acc::PresentOp::create(builder, loc,
      entry->getArgument(0), /*structured=*/true, /*implicit=*/false);
  auto cache = mlir::acc::CacheOp::create(builder, loc, entry->getArgument(0),
      /*structured=*/false, /*implicit=*/false);

  EXPECT_TRUE(getStoredValues(present).empty());
  EXPECT_TRUE(getStoredValues(cache).empty());
}

TEST_F(FortranObjectStoreOpInterfaceTest, AccCopyout) {
  // acc.copyout copies the data of the device copy %dev into %x.
  //
  //   acc.copyout accPtr(%dev : !fir.ref<i32>) to varPtr(%x : !fir.ref<i32>)
  //   {Operand | Contents, %dev} -> {%x}
  mlir::Type ref = fir::ReferenceType::get(i32());
  mlir::Block *entry =
      addFunc("acc_copyout", {ref, ref, allocatableRef(), allocatableRef()});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  mlir::Location loc = module->getLoc();
  auto copyout = mlir::acc::CopyoutOp::create(builder, loc,
      /*accVar=*/entry->getArgument(1), /*var=*/entry->getArgument(0),
      /*structured=*/true, /*implicit=*/false);

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(copyout);
  ASSERT_EQ(stored.size(), 1u);
  expectStored(stored[0],
      fir::StoredSourceKind::Operand | fir::StoredSourceKind::Contents,
      &copyout.getAccVarMutable(), &copyout.getVarMutable());

  // The data of a descriptor in memory is two dereferences of its address.
  //
  //   acc.copyout
  //       accPtr(%devA : !fir.ref<!fir.box<!fir.heap<!fir.array<?xi32>>>>)
  //       to varPtr(%a : !fir.ref<!fir.box<!fir.heap<!fir.array<?xi32>>>>)
  //   {Unknown} -> {%a}
  auto boxCopyout = mlir::acc::CopyoutOp::create(builder, loc,
      /*accVar=*/entry->getArgument(3), /*var=*/entry->getArgument(2),
      /*structured=*/true, /*implicit=*/false);
  stored = getStoredValues(boxCopyout);
  ASSERT_EQ(stored.size(), 1u);
  expectStored(stored[0], fir::StoredSourceKind::Unknown, nullptr,
      &boxCopyout.getVarMutable());
}

TEST_F(FortranObjectStoreOpInterfaceTest, AccDetachAndDelete) {
  // The runtime sets the device copy %devP of the pointer to the value of the
  // pointer on the host, and the memory effects of acc.detach attribute that
  // store to the state of the runtime. acc.delete stores nothing.
  //
  //   acc.detach
  //       accPtr(%devP : !fir.ref<!fir.box<!fir.ptr<!fir.array<?xi32>>>>)
  //   {Unknown} -> {unknown place}
  //   acc.delete
  //       accPtr(%devP : !fir.ref<!fir.box<!fir.ptr<!fir.array<?xi32>>>>)
  mlir::Block *entry = addFunc("acc_detach_delete", {pointerRef()});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  mlir::Location loc = module->getLoc();
  auto detach = mlir::acc::DetachOp::create(builder, loc, entry->getArgument(0),
      /*structured=*/true, /*implicit=*/false);
  auto del = mlir::acc::DeleteOp::create(builder, loc, entry->getArgument(0),
      /*structured=*/true, /*implicit=*/false);

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(detach);
  ASSERT_EQ(stored.size(), 1u);
  expectStored(stored[0], fir::StoredSourceKind::Unknown, nullptr, nullptr);

  EXPECT_TRUE(getStoredValues(del).empty());
}

TEST_F(FortranObjectStoreOpInterfaceTest, AccDataConstruct) {
  // A construct performs the mappings that the acc.map_info operations among
  // its operands describe: the device copy may receive the data of the
  // variable, and the variable may receive the data of the device copy.
  // acc.map_info itself stores nothing.
  //
  //   %map = acc.map_info varPtr(%x : !fir.ref<i32>) mapFlags(to,from)
  //       -> !fir.ref<i32>
  //   acc.data dataOperands(%map : !fir.ref<i32>) {...}
  //   {Operand | Contents, %map} -> {unknown place}
  //   {Unknown} -> {%map}
  mlir::Type ref = fir::ReferenceType::get(i32());
  mlir::Block *entry = addFunc("acc_data", {ref});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  mlir::Location loc = module->getLoc();
  auto createData = [&](mlir::Value operand) {
    return mlir::acc::DataOp::create(builder, loc, /*ifCond=*/mlir::Value{},
        /*asyncOperands=*/{}, /*asyncOperandsDeviceType=*/nullptr,
        /*asyncOnly=*/nullptr, /*waitOperands=*/{},
        /*waitOperandsSegments=*/nullptr, /*waitOperandsDeviceType=*/nullptr,
        /*hasWaitDevnum=*/nullptr, /*waitOnly=*/nullptr,
        /*dataClauseOperands=*/operand, /*defaultAttr=*/nullptr);
  };
  auto map = mlir::acc::MapInfoOp::create(builder, loc, ref,
      entry->getArgument(0), /*varType=*/i32(),
      mlir::acc::MapFlags::to | mlir::acc::MapFlags::from);
  auto data = createData(map.getAccVar());

  EXPECT_TRUE(getStoredValues(map).empty());
  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(data);
  ASSERT_EQ(stored.size(), 2u);
  mlir::OpOperand &operand = data.getDataClauseOperandsMutable()[0];
  expectStored(stored[0],
      fir::StoredSourceKind::Operand | fir::StoredSourceKind::Contents,
      &operand, nullptr);
  expectStored(stored[1], fir::StoredSourceKind::Unknown, nullptr, &operand);

  // Until acc.map_info operations replace them, the data clause operations
  // do the stores, and the construct does none.
  //
  //   %dev = acc.copyin varPtr(%x : !fir.ref<i32>) -> !fir.ref<i32>
  //   acc.data dataOperands(%dev : !fir.ref<i32>) {...}
  auto copyin = mlir::acc::CopyinOp::create(builder, loc, entry->getArgument(0),
      /*structured=*/true, /*implicit=*/false);
  EXPECT_TRUE(getStoredValues(createData(copyin.getAccVar())).empty());
}

TEST_F(FortranObjectStoreOpInterfaceTest, AccAtomic) {
  // acc.atomic.read stores the contents of %x into %v, acc.atomic.write stores
  // %e into %x, and acc.atomic.update stores into %x the value that its region
  // computes.
  //
  //   acc.atomic.read %v = %x : !fir.ref<i32>, !fir.ref<i32>, i32
  //   {Operand | Contents, %x} -> {%v}
  //   acc.atomic.write %x = %e : !fir.ref<i32>, i32
  //   {Operand, %e} -> {%x}
  //   acc.atomic.update %x : !fir.ref<i32> {...}
  //   {Unknown} -> {%x}
  mlir::Type ref = fir::ReferenceType::get(i32());
  mlir::Block *entry = addFunc("acc_atomic", {ref, ref, i32()});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  mlir::Location loc = module->getLoc();
  auto read = mlir::acc::AtomicReadOp::create(builder, loc,
      /*x=*/entry->getArgument(0), /*v=*/entry->getArgument(1), i32(),
      /*ifCond=*/mlir::Value{});
  auto write = mlir::acc::AtomicWriteOp::create(builder, loc,
      /*x=*/entry->getArgument(0), /*expr=*/entry->getArgument(2),
      /*ifCond=*/mlir::Value{});
  auto update = mlir::acc::AtomicUpdateOp::create(builder, loc,
      /*x=*/entry->getArgument(0), /*ifCond=*/mlir::Value{});

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(read);
  ASSERT_EQ(stored.size(), 1u);
  expectStored(stored[0],
      fir::StoredSourceKind::Operand | fir::StoredSourceKind::Contents,
      &read.getXMutable(), &read.getVMutable());

  stored = getStoredValues(write);
  ASSERT_EQ(stored.size(), 1u);
  expectStored(stored[0], fir::StoredSourceKind::Operand,
      &write.getExprMutable(), &write.getXMutable());

  stored = getStoredValues(update);
  ASSERT_EQ(stored.size(), 1u);
  expectStored(stored[0], fir::StoredSourceKind::Unknown, nullptr,
      &update.getXMutable());
}

TEST_F(FortranObjectStoreOpInterfaceTest, AccReductionAccumulate) {
  // acc.reduction_accumulate stores into %r a value computed from %v and the
  // contents of %r.
  //
  //   acc.reduction_accumulate %v to %r <add>
  //       par_dims(#acc<par_dims[thread_x]>) : i32 -> !fir.ref<i32>
  //   {Operand, %v} -> {%r}
  //   {Operand | Contents, %r} -> {%r}
  mlir::Block *entry = addFunc("acc_reduction_accumulate",
      {i32(), fir::ReferenceType::get(i32()), arrayRef(),
          mlir::IndexType::get(&context)});
  auto builder = mlir::OpBuilder::atBlockBegin(entry);
  mlir::Location loc = module->getLoc();
  auto parDims = mlir::acc::GPUParallelDimsAttr::get(
      &context, {mlir::acc::GPUParallelDimAttr::threadXDim(&context)});
  auto accumulate = mlir::acc::ReductionAccumulateOp::create(builder, loc,
      /*value=*/entry->getArgument(0), /*memref=*/entry->getArgument(1),
      mlir::acc::ReductionOperator::AccAdd, parDims);

  llvm::SmallVector<fir::StoredValue> stored = getStoredValues(accumulate);
  ASSERT_EQ(stored.size(), 2u);
  expectStored(stored[0], fir::StoredSourceKind::Operand,
      &accumulate.getValueMutable(), &accumulate.getMemrefMutable());
  expectStored(stored[1],
      fir::StoredSourceKind::Operand | fir::StoredSourceKind::Contents,
      &accumulate.getMemrefMutable(), &accumulate.getMemrefMutable());

  // acc.reduction_accumulate_array stores into %a values computed from the
  // contents of %a.
  //
  //   %b = acc.bounds extent(%n : index)
  //   acc.reduction_accumulate_array %a bounds(%b) <add>
  //       par_dims(#acc<par_dims[thread_x]>) : !fir.ref<!fir.array<10xi32>>
  //   {Operand | Contents, %a} -> {%a}
  auto bounds =
      mlir::acc::DataBoundsOp::create(builder, loc, entry->getArgument(3));
  auto accumulateArray = mlir::acc::ReductionAccumulateArrayOp::create(builder,
      loc, /*memref=*/entry->getArgument(2), bounds,
      mlir::acc::ReductionOperator::AccAdd, parDims);
  stored = getStoredValues(accumulateArray);
  ASSERT_EQ(stored.size(), 1u);
  expectStored(stored[0],
      fir::StoredSourceKind::Operand | fir::StoredSourceKind::Contents,
      &accumulateArray.getMemrefMutable(), &accumulateArray.getMemrefMutable());
}

} // namespace
