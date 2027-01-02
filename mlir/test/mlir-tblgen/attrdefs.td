// RUN: mlir-tblgen -gen-attrdef-decls -I %S/../../include %s | FileCheck %s --check-prefix=DECL
// RUN: mlir-tblgen -gen-attrdef-defs -I %S/../../include %s | FileCheck %s --check-prefix=DEF
// RUN: mlir-tblgen -gen-attrdef-decls -attrdefs-registration-name=Ext -I %S/../../include %s | FileCheck %s --check-prefix=NAME
// RUN: mlir-tblgen -gen-attrdef-defs -attrdefs-registration-name=Ext -I %S/../../include %s | FileCheck %s --check-prefix=NAME

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/OpBase.td"

// DECL: #ifdef GET_ATTRDEF_CLASSES
// DECL: #undef GET_ATTRDEF_CLASSES

// DECL: namespace mlir {
// DECL: class AsmParser;
// DECL: class AsmPrinter;
// DECL: } // namespace mlir

// DEF: #ifdef GET_ATTRDEF_LIST
// DEF: #undef GET_ATTRDEF_LIST
// DEF: ::test::IndexAttr,
// DEF: ::test::SimpleAAttr,
// DEF: ::test::CompoundAAttr,
// DEF: ::test::SingleParameterAttr

// DEF-LABEL: ::mlir::OptionalParseResult generatedTestDialectAttributeParser(
// DEF-SAME: ::mlir::AsmParser &parser,
// DEF-SAME: ::llvm::StringRef *mnemonic, ::mlir::Type type,
// DEF-SAME: ::mlir::Attribute &value) {
// DEF: return ::mlir::AsmParser::KeywordSwitch<::mlir::OptionalParseResult>(parser, mnemonic)
// DEF: .Case(::test::IndexAttr::getMnemonic()
// DEF-NEXT:   value = ::test::IndexAttr::parse(parser, type);
// DEF-NEXT:   return ::mlir::success(!!value);
// DEF: .Case(::test::CompoundAAttr::getMnemonic()
// DEF-NEXT: value = ::test::CompoundAAttr::parse(parser, type);
// DEF-NEXT: return ::mlir::success(!!value);
// DEF-NEXT: })
// DEF: .Default([&](llvm::StringRef keyword,
// DEF-NEXT:   *mnemonic = keyword;
// DEF-NEXT:   return std::nullopt;
// DEF: ::llvm::LogicalResult generatedTestDialectAttributePrinter(

// Without partitions, the dispatch functions are also available under their
// former names.
// DEF: /// Kept for compatibility, use `generatedTestDialectAttributeParser` and `generatedTestDialectAttributePrinter` instead.
// DEF-NEXT: {{\[\[}}maybe_unused{{\]\]}} static ::mlir::OptionalParseResult generatedAttributeParser(::mlir::AsmParser &parser, ::llvm::StringRef *mnemonic, ::mlir::Type type, ::mlir::Attribute &value) {
// DEF-NEXT:   return ::test::generatedTestDialectAttributeParser(parser, mnemonic, type, value);
// DEF-NEXT: }
// DEF: {{\[\[}}maybe_unused{{\]\]}} static ::llvm::LogicalResult generatedAttributePrinter(::mlir::Attribute def, ::mlir::AsmPrinter &printer) {
// DEF-NEXT:   return ::test::generatedTestDialectAttributePrinter(def, printer);
// DEF-NEXT: }

def Test_Dialect: Dialect {
// DECL-NOT: TestDialect
// DEF-NOT: TestDialect
    let name = "TestDialect";
    let cppNamespace = "::test";
    let useDefaultAttributeRegistration = 1;
}

class TestAttr<string name> : AttrDef<Test_Dialect, name> { }

def C_IndexAttr : TestAttr<"Index"> {
    let mnemonic = "index";

    let parameters = (
      ins
      StringRefParameter<"Label for index">:$label
    );
  let hasCustomAssemblyFormat = 1;

// DECL-LABEL: class IndexAttr : public ::mlir::Attribute
// DECL: static constexpr ::llvm::StringLiteral getMnemonic() {
// DECL:   return {"index"};
// DECL: }
// DECL: static ::mlir::Attribute parse(
// DECL-SAME: ::mlir::AsmParser &odsParser, ::mlir::Type odsType);
// DECL: void print(::mlir::AsmPrinter &odsPrinter) const;
}

def A_SimpleAttrA : TestAttr<"SimpleA"> {
  let attrName = "test.simple";
// DECL: class SimpleAAttr : public ::mlir::Attribute
}

// A more complex parameterized type
def B_CompoundAttrA : TestAttr<"CompoundA"> {
  let summary = "A more complex parameterized attribute";
  let description = "This attribute is to test a reasonably complex attribute";
  let mnemonic = "cmpnd_a";
  let parameters = (
      ins
      "int":$widthOfSomething,
      "::test::SimpleTypeA": $exampleTdType,
      APFloatParameter<"">: $apFloat,
      ArrayRefParameter<"int", "Matrix dimensions">:$dims,
      AttributeSelfTypeParameter<"">:$inner
  );

  let genVerifyDecl = 1;
  let hasCustomAssemblyFormat = 1;

// DECL-LABEL: class CompoundAAttr : public ::mlir::Attribute
// DECL: static CompoundAAttr getChecked(::llvm::function_ref<::mlir::InFlightDiagnostic()> emitError, ::mlir::MLIRContext *context, int widthOfSomething, ::test::SimpleTypeA exampleTdType, ::llvm::APFloat apFloat, ::llvm::ArrayRef<int> dims, ::mlir::Type inner);
// DECL: static ::llvm::LogicalResult verify(::llvm::function_ref<::mlir::InFlightDiagnostic()> emitError, int widthOfSomething, ::test::SimpleTypeA exampleTdType, ::llvm::APFloat apFloat, ::llvm::ArrayRef<int> dims, ::mlir::Type inner);
// DECL: static constexpr ::llvm::StringLiteral getMnemonic() {
// DECL:   return {"cmpnd_a"};
// DECL: }
// DECL: static ::mlir::Attribute parse(
// DECL-SAME: ::mlir::AsmParser &odsParser, ::mlir::Type odsType);
// DECL: void print(::mlir::AsmPrinter &odsPrinter) const;
// DECL: int getWidthOfSomething() const;
// DECL: ::test::SimpleTypeA getExampleTdType() const;
// DECL: ::llvm::APFloat getApFloat() const;
// DECL: ::mlir::Type getInner() const;

// Check that AttributeSelfTypeParameter is handled properly.
// DEF-LABEL: struct CompoundAAttrStorage
// DEF: CompoundAAttrStorage(
// DEF-SAME: inner(std::move(inner))

// DEF: bool operator==(const KeyTy &tblgenKey) const {
// DEF-NEXT: return
// DEF-SAME: (widthOfSomething == std::get<0>(tblgenKey)) &&
// DEF-SAME: (exampleTdType == std::get<1>(tblgenKey)) &&
// DEF-SAME: (apFloat.bitwiseIsEqual(std::get<2>(tblgenKey))) &&
// DEF-SAME: (dims == std::get<3>(tblgenKey)) &&
// DEF-SAME: (inner == std::get<4>(tblgenKey));

// DEF: static CompoundAAttrStorage *construct
// DEF: return new (allocator.allocate<CompoundAAttrStorage>())
// DEF-SAME: CompoundAAttrStorage(std::move(widthOfSomething), std::move(exampleTdType), std::move(apFloat), std::move(dims), std::move(inner));

// DEF: CompoundAAttr CompoundAAttr::getChecked(
// DEF-SAME:   int widthOfSomething, ::test::SimpleTypeA exampleTdType, ::llvm::APFloat apFloat, ::llvm::ArrayRef<int> dims, ::mlir::Type inner
// DEF-SAME: )
// DEF-NEXT: return Base::getChecked(emitError, context, std::move(widthOfSomething), std::move(exampleTdType), std::move(apFloat), std::move(dims), std::move(inner));

// DEF: ::mlir::Type CompoundAAttr::getInner() const {
// DEF-NEXT: return getImpl()->inner;
}

def D_SingleParameterAttr : TestAttr<"SingleParameter"> {
  let parameters = (
    ins
    "int": $num
  );
  let attrName = "test.single_parameter";
// DECL-LABEL: struct SingleParameterAttrStorage;
// DECL-LABEL: class SingleParameterAttr
// DECL-SAME:  detail::SingleParameterAttrStorage
}

def F_ParamWithAccessorTypeAttr : TestAttr<"ParamWithAccessorType"> {
  let parameters = (ins AttrParameter<"std::string", "", "StringRef">:$param);
  let attrName = "test.param_with_accessor_type";
}

// DECL-LABEL: class ParamWithAccessorTypeAttr
// DECL: StringRef getParam()
// DEF: ParamWithAccessorTypeAttrStorage
// DEF: ParamWithAccessorTypeAttrStorage(std::string param)
// DEF: StringRef ParamWithAccessorTypeAttr::getParam()

def G_BuilderWithReturnTypeAttr : TestAttr<"BuilderWithReturnType"> {
  let parameters = (ins "int":$a);
  let genVerifyDecl = 1;
  let builders = [AttrBuilder<(ins), [{ return {}; }], "::mlir::Attribute">];
  let attrName = "test.builder_with_return_type";
}

// DECL-LABEL: class BuilderWithReturnTypeAttr
// DECL: ::mlir::Attribute get(
// DECL: ::mlir::Attribute getChecked(

def H_TestExtraClassAttr : TestAttr<"TestExtraClass"> {
  let extraClassDeclaration = [{
    /// Test Method
    static int getFoo(int i);
  }];
  let extraClassDefinition = [{
    int $cppClass::getFoo(int i) {
      return i+1;
    }
  }];
  let attrName = "test.test_extra_class";
}

// DECL-LABEL: TestExtraClassAttr : public ::mlir::Attribute
// DECL: /// Test Method
// DECL-NEXT: static int getFoo(int i);

// DEF-LABEL: int TestExtraClassAttr::getFoo(int i) {
// DEF: return i+1;
// DEF-NEXT: }

def I_TestGenMnemonicAliasAttr : TestAttr<"TestGenMnemonicAlias"> {
  let mnemonic = "test_gen_mnemonic_alias";
  let genMnemonicAlias = 1;
}

// DECL-LABEL: class TestGenMnemonicAliasAttr : public ::mlir::Attribute
// DECL-SAME: ::mlir::OpAsmAttrInterface::Trait
// DECL: ::mlir::OpAsmAliasResult getAlias(::llvm::raw_ostream &os) const;

// DEF-LABEL: ::mlir::OpAsmAliasResult TestGenMnemonicAliasAttr::getAlias(::llvm::raw_ostream &os) const {
// DEF-NEXT: os << "test_gen_mnemonic_alias";
// DEF-NEXT: return ::mlir::OpAsmAliasResult::OverridableAlias;
// DEF-NEXT: }

def J_CustomStorageCtorAttr : AttrDef<Test_Dialect, "CustomStorageCtorAttr"> {
  let attrName = "test_custom_storage_ctor_attr";
  let parameters = (ins "bool":$flag);
  let hasStorageCustomConstructor = 1;
}

// Note: ';' at the end of construct method declaration is important - otherwise
// one cannot provide custom definition

// DEF-LABEL: struct CustomStorageCtorAttrAttrStorage : public ::mlir::AttributeStorage
// DEF: static CustomStorageCtorAttrAttrStorage *construct
// DEF-SAME: (::mlir::AttributeStorageAllocator &allocator, KeyTy &&tblgenKey);

def K_DeprecatedBuilderAttr : TestAttr<"DeprecatedBuilder"> {
  let parameters = (ins "int":$a);
  let genVerifyDecl = 1;
  let builders = [
    AttrBuilder<(ins "unsigned":$a)>,
    DeprecatedAttrBuilder<"use the unsigned builder", (ins "float":$a)>,
    DeprecatedAttrBuilderWithInferredContext<"do not infer the context",
        (ins "::mlir::Type":$type), [{ return {}; }], "::mlir::Attribute">
  ];
  let attrName = "test.deprecated_builder";
}

// Only the methods of the deprecated builders are marked.
// DECL-LABEL: class DeprecatedBuilderAttr : public ::mlir::Attribute
// DECL: using Base::getChecked;
// DECL-NEXT: static DeprecatedBuilderAttr get(::mlir::MLIRContext *context, int a);
// DECL-NEXT: static DeprecatedBuilderAttr getChecked(::llvm::function_ref<::mlir::InFlightDiagnostic()> emitError, ::mlir::MLIRContext *context, int a);
// DECL-NEXT: static DeprecatedBuilderAttr get(::mlir::MLIRContext *context, unsigned a);
// DECL-NEXT: static DeprecatedBuilderAttr getChecked(::llvm::function_ref<::mlir::InFlightDiagnostic()> emitError, ::mlir::MLIRContext *context, unsigned a);
// DECL-NEXT{LITERAL}: [[deprecated("use the unsigned builder")]]
// DECL-NEXT: static DeprecatedBuilderAttr get(::mlir::MLIRContext *context, float a);
// DECL-NEXT{LITERAL}: [[deprecated("use the unsigned builder")]]
// DECL-NEXT: static DeprecatedBuilderAttr getChecked(::llvm::function_ref<::mlir::InFlightDiagnostic()> emitError, ::mlir::MLIRContext *context, float a);
// DECL-NEXT{LITERAL}: [[deprecated("do not infer the context")]]
// DECL-NEXT: static ::mlir::Attribute get(::mlir::Type type);
// DECL-NEXT{LITERAL}: [[deprecated("do not infer the context")]]
// DECL-NEXT: static ::mlir::Attribute getChecked(::llvm::function_ref<::mlir::InFlightDiagnostic()> emitError, ::mlir::Type type);

// The registration hook registers every attribute.
// DECL: class TestDialect;
// DECL-NEXT: /// Registers the attributes defined in this file with `dialect`.
// DECL-NEXT: void registerTestDialectAttributes(TestDialect *dialect);

// DEF: void registerTestDialectAttributes(TestDialect *dialect) {
// DEF-NEXT:   ::mlir::AbstractAttribute::insert<IndexAttr>(*dialect);
// DEF-NEXT:   ::mlir::AbstractAttribute::insert<SimpleAAttr>(*dialect);
// DEF:        ::mlir::AbstractAttribute::insert<CustomStorageCtorAttrAttr>(*dialect);
// DEF-NEXT:   ::mlir::AbstractAttribute::insert<DeprecatedBuilderAttr>(*dialect);
// DEF-NEXT: }

// NAME: void registerExtAttributes(TestDialect *dialect)
