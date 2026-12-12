//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Unit tests for the diagnostics of the struct and union bytecode readers. The
// writer never produces an invalid record, so the invalid encodings are written
// by a writer callback.
//
//===----------------------------------------------------------------------===//

#include "mlir/Bytecode/BytecodeImplementation.h"
#include "mlir/Bytecode/BytecodeReader.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/IR/CIRTypes.h"
#include "llvm/Support/MemoryBufferRef.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

using namespace mlir;
using namespace cir;
using ::testing::HasSubstr;

namespace {

/// Keeps the first value written, if it is a varint.
struct TypeCodeRecorder : DialectBytecodeWriter {
  std::optional<uint64_t> code;
  bool wroteFirst = false;

  void writeVarInt(uint64_t value) override {
    if (!wroteFirst)
      code = value;
    wroteFirst = true;
  }
  void write() { wroteFirst = true; }
  void writeAttribute(Attribute) override { write(); }
  void writeOptionalAttribute(Attribute) override { write(); }
  void writeType(Type) override { write(); }
  void writeResourceHandle(const AsmDialectResourceHandle &) override {
    write();
  }
  void writeSignedVarInt(int64_t) override { write(); }
  void writeAPIntWithKnownWidth(const APInt &) override { write(); }
  void writeAPFloatWithKnownSemantics(const APFloat &) override { write(); }
  void writeOwnedString(StringRef) override { write(); }
  void writeOwnedBlob(ArrayRef<char>) override { write(); }
  void writeUnownedBlob(ArrayRef<char>) override { write(); }
  void writeOwnedBool(bool) override { write(); }
  int64_t getBytecodeVersion() const override { return 0; }
  FailureOr<const DialectVersion *>
  getDialectVersion(StringRef) const override {
    return failure();
  }
};

/// The generator gives no access to the type codes, so this relies on every
/// generated type writer emitting its type code as its first value, a varint.
uint64_t getTypeCode(Type type) {
  TypeCodeRecorder recorder;
  auto *iface =
      type.getDialect().getRegisteredInterface<BytecodeDialectInterface>();
  EXPECT_TRUE(succeeded(iface->writeType(type, recorder)));
  EXPECT_TRUE(recorder.code)
      << "the generated type writer no longer starts with the type code";
  return recorder.code.value_or(0);
}

using EncodeFn =
    llvm::function_ref<void(MLIRContext &, DialectBytecodeWriter &)>;

class RecordBytecodeTest : public ::testing::Test {
protected:
  static void SetUpTestSuite() {
    MLIRContext context;
    context.loadDialect<CIRDialect>();
    auto name = StringAttr::get(&context, "R");
    structCode =
        getTypeCode(StructType::get(&context, name, /*is_class=*/false));
    unionCode = getTypeCode(UnionType::get(&context, name));
  }

  static inline uint64_t structCode;
  static inline uint64_t unionCode;

  /// Write a module that refers to one record, encoded by `encode`.
  static std::string write(EncodeFn encode) {
    MLIRContext context;
    context.loadDialect<CIRDialect>();
    auto placeholder = StructType::get(
        &context, StringAttr::get(&context, "placeholder"), /*is_class=*/false);
    OwningOpRef<ModuleOp> module = ModuleOp::create(UnknownLoc::get(&context));
    (*module)->setAttr("test.record", TypeAttr::get(placeholder));

    BytecodeWriterConfig config;
    config.attachTypeCallback(
        [&](Type type, std::optional<StringRef> &dialectGroupName,
            DialectBytecodeWriter &writer) -> LogicalResult {
          if (type != placeholder)
            return failure();
          dialectGroupName = "cir";
          encode(context, writer);
          return success();
        });
    std::string bytecode;
    llvm::raw_string_ostream os(bytecode);
    EXPECT_TRUE(succeeded(writeBytecodeToFile(*module, os, config)));
    return bytecode;
  }

  /// Read `bytecode`, after `setup` has prepared the context, and return the
  /// diagnostics.
  static std::string read(
      llvm::StringRef bytecode,
      llvm::function_ref<void(MLIRContext &)> setup = [](MLIRContext &) {}) {
    MLIRContext context;
    context.loadDialect<CIRDialect>();
    setup(context);
    std::string diagnostics;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic &diag) {
      diagnostics += diag.str() + "\n";
      return success();
    });
    Block block;
    ParserConfig config(&context);
    EXPECT_TRUE(failed(readBytecodeFile(
        llvm::MemoryBufferRef(bytecode, "records"), &block, config)));
    return diagnostics;
  }

  static IntType getS32(MLIRContext &context) {
    return IntType::get(&context, 32, /*isSigned=*/true);
  }

  /// A null `name` writes an anonymous struct.
  static void writeStruct(DialectBytecodeWriter &writer, StringAttr name,
                          bool incomplete, ArrayRef<Type> members,
                          ArrayRef<uint64_t> memberKinds, bool packed = false) {
    writer.writeVarInt(structCode);
    writer.writeOptionalAttribute(name);
    writer.writeOwnedBool(/*is_class=*/false);
    writer.writeOwnedBool(incomplete);
    writer.writeOwnedBool(packed);
    writer.writeTypes(members);
    writer.writeList(memberKinds,
                     [&](uint64_t kind) { writer.writeVarInt(kind); });
  }

  /// A null `name` writes an anonymous union.
  static void writeUnion(DialectBytecodeWriter &writer, StringAttr name,
                         bool incomplete, ArrayRef<Type> members, Type padding,
                         ArrayRef<uint64_t> memberKinds) {
    writer.writeVarInt(unionCode);
    writer.writeOptionalAttribute(name);
    writer.writeOwnedBool(incomplete);
    writer.writeOwnedBool(/*packed=*/false);
    writer.writeTypes(members);
    writer.writeOwnedBool(static_cast<bool>(padding));
    if (padding)
      writer.writeType(padding);
    writer.writeList(memberKinds,
                     [&](uint64_t kind) { writer.writeVarInt(kind); });
  }

  static constexpr uint64_t data =
      static_cast<uint64_t>(RecordMemberKind::Data);
  static constexpr uint64_t pad = static_cast<uint64_t>(RecordMemberKind::Pad);
};

TEST_F(RecordBytecodeTest, EmptyName) {
  std::string diags =
      read(write([](MLIRContext &context, DialectBytecodeWriter &writer) {
        writeStruct(writer, StringAttr::get(&context, ""), /*incomplete=*/true,
                    {}, {});
      }));
  EXPECT_THAT(diags, HasSubstr("identified records cannot have an empty name"));
}

TEST_F(RecordBytecodeTest, IncompleteAnonymous) {
  std::string diags =
      read(write([](MLIRContext &, DialectBytecodeWriter &writer) {
        writeStruct(writer, StringAttr(), /*incomplete=*/true, {}, {});
      }));
  EXPECT_THAT(diags, HasSubstr("anonymous records must be complete"));
}

// Each part of a body: members, packing, member kinds, and union padding.
TEST_F(RecordBytecodeTest, IncompleteWithBody) {
  auto expectRejected = [](EncodeFn encode, llvm::StringRef name) {
    std::string diags = read(write(encode));
    EXPECT_THAT(
        diags,
        HasSubstr(("incomplete record '" + name + "' has a body").str()));
  };
  expectRejected(
      [](MLIRContext &context, DialectBytecodeWriter &writer) {
        writeStruct(writer, StringAttr::get(&context, "R"), /*incomplete=*/true,
                    {getS32(context)}, {data});
      },
      "R");
  expectRejected(
      [](MLIRContext &context, DialectBytecodeWriter &writer) {
        writeStruct(writer, StringAttr::get(&context, "R"), /*incomplete=*/true,
                    {}, {}, /*packed=*/true);
      },
      "R");
  expectRejected(
      [](MLIRContext &context, DialectBytecodeWriter &writer) {
        writeStruct(writer, StringAttr::get(&context, "R"), /*incomplete=*/true,
                    {}, {data});
      },
      "R");
  expectRejected(
      [](MLIRContext &context, DialectBytecodeWriter &writer) {
        writeUnion(writer, StringAttr::get(&context, "U"), /*incomplete=*/true,
                   {}, IntType::get(&context, 8, /*isSigned=*/false), {});
      },
      "U");
}

TEST_F(RecordBytecodeTest, InvalidMemberKind) {
  std::string diags =
      read(write([](MLIRContext &context, DialectBytecodeWriter &writer) {
        writeStruct(writer, StringAttr::get(&context, "R"),
                    /*incomplete=*/false, {getS32(context)}, {99});
      }));
  EXPECT_THAT(diags, HasSubstr("invalid RecordMemberKind value 99"));
}

TEST_F(RecordBytecodeTest, AnonymousMemberKindCount) {
  std::string diags =
      read(write([](MLIRContext &context, DialectBytecodeWriter &writer) {
        writeStruct(writer, StringAttr(), /*incomplete=*/false,
                    {getS32(context)}, {});
      }));
  EXPECT_THAT(diags, HasSubstr("expected 1 member kinds, got 0"));
}

TEST_F(RecordBytecodeTest, NamedVoidMember) {
  std::string diags =
      read(write([](MLIRContext &context, DialectBytecodeWriter &writer) {
        writeStruct(writer, StringAttr::get(&context, "R"),
                    /*incomplete=*/false, {VoidType::get(&context)}, {data});
      }));
  EXPECT_THAT(diags, HasSubstr("record member at index 0 cannot be void"));
}

TEST_F(RecordBytecodeTest, NonCIRMember) {
  std::string diags =
      read(write([](MLIRContext &context, DialectBytecodeWriter &writer) {
        writeStruct(writer, StringAttr::get(&context, "R"),
                    /*incomplete=*/false, {IntegerType::get(&context, 32)},
                    {data});
      }));
  EXPECT_THAT(diags, HasSubstr("record member at index 0 must be a CIR type"));
}

TEST_F(RecordBytecodeTest, UnionPadKind) {
  std::string diags =
      read(write([](MLIRContext &context, DialectBytecodeWriter &writer) {
        writeUnion(writer, StringAttr::get(&context, "U"), /*incomplete=*/false,
                   {getS32(context)}, Type(), {pad});
      }));
  EXPECT_THAT(diags, HasSubstr("a union member cannot be marked pad"));
}

TEST_F(RecordBytecodeTest, UnionPadding) {
  std::string diags =
      read(write([](MLIRContext &context, DialectBytecodeWriter &writer) {
        writeUnion(writer, StringAttr::get(&context, "U"), /*incomplete=*/false,
                   {getS32(context)}, getS32(context), {data});
      }));
  EXPECT_THAT(diags,
              HasSubstr("union padding must be !u8i or an array of !u8i"));
}

TEST_F(RecordBytecodeTest, AnonymousUnionPadKind) {
  std::string diags =
      read(write([](MLIRContext &context, DialectBytecodeWriter &writer) {
        writeUnion(writer, StringAttr(), /*incomplete=*/false,
                   {getS32(context)}, Type(), {pad});
      }));
  EXPECT_THAT(diags, HasSubstr("a union member cannot be marked pad"));
}

// A context that already holds the record with another body.
TEST_F(RecordBytecodeTest, StructRedefined) {
  std::string diags =
      read(write([](MLIRContext &context, DialectBytecodeWriter &writer) {
             writeStruct(writer, StringAttr::get(&context, "R"),
                         /*incomplete=*/false, {getS32(context)}, {data});
           }),
           [](MLIRContext &context) {
             auto existing = StructType::get(
                 &context, StringAttr::get(&context, "R"), /*is_class=*/false);
             existing.complete({IntType::get(&context, 8, /*isSigned=*/true)},
                               /*packed=*/false, {RecordMemberKind::Data});
           });
  EXPECT_THAT(diags, HasSubstr("record 'R' redefined with a different body"));
}

TEST_F(RecordBytecodeTest, UnionRedefined) {
  std::string diags = read(
      write([](MLIRContext &context, DialectBytecodeWriter &writer) {
        writeUnion(writer, StringAttr::get(&context, "U"), /*incomplete=*/false,
                   {getS32(context)}, Type(), {data});
      }),
      [](MLIRContext &context) {
        auto existing =
            UnionType::get(&context, StringAttr::get(&context, "U"));
        existing.complete({IntType::get(&context, 8, /*isSigned=*/true)},
                          /*packed=*/false, /*padding=*/Type(),
                          {RecordMemberKind::Data});
      });
  EXPECT_THAT(diags, HasSubstr("record 'U' redefined with a different body"));
}

} // namespace
