// RUN: mlir-tblgen -gen-enum-decls -I %S/../../include -I %S/../../../llvm/include %s \
// RUN:   | FileCheck %s --check-prefix=ENUM-DECL
// RUN: mlir-tblgen -gen-enum-defs -I %S/../../include -I %S/../../../llvm/include %s \
// RUN:   | FileCheck %s --check-prefix=ENUM-DEF
// RUN: mlir-tblgen -gen-op-decls -I %S/../../include -I %S/../../../llvm/include %s \
// RUN:   | FileCheck %s --check-prefix=OP-DECL
// RUN: mlir-tblgen -gen-op-defs -I %S/../../include -I %S/../../../llvm/include %s \
// RUN:   | FileCheck %s --check-prefix=OP-DEF
// RUN: mlir-tblgen -gen-attrdef-doc -dialect=test -I %S/../../include -I %S/../../../llvm/include %s \
// RUN:   | FileCheck %s --check-prefix=DOC

// Check that an enum shared with LLVM can be used for an MLIR enum attribute
// (EnumAttr) as well as for an enum property (EnumProp).

include "mlir/Dialect/LLVMIR/LLVMSharedEnum.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/Properties.td"

// The shared enum, as it would be defined in a <Target>Enums.td file. Blue has
// a sparse value and a custom spelling.
class TestColorCase<string name, int value, string asmName = !tolower(name)>
    : LLVMEnumCase<name, value, asmName>;
def ColorRed : TestColorCase<"Red", 0>;
def ColorGreen : TestColorCase<"Green", 1>;
def ColorBlue : TestColorCase<"Blue", 4, "blu">;
def TestColor : LLVMEnum<"TestColorCase", !instances<TestColorCase>()> {
  let Summary = "color";
}

def Test_Dialect : Dialect {
  let name = "test";
  let cppNamespace = "::test";
}

def Test_Color : LLVM_SharedI32Enum<"Color", TestColor> {
  let cppNamespace = "::test";
}
def Test_ColorAttr : EnumAttr<Test_Dialect, Test_Color, "color">;

def Test_Op : Op<Test_Dialect, "op"> {
  let arguments = (ins
    Test_ColorAttr:$attr,
    EnumProp<Test_Color>:$prop,
    DefaultValuedEnumProp<Test_Color, Test_Color.enumerants[2]>:$defaultProp
  );
  let assemblyFormat = "$attr $prop $defaultProp attr-dict";
}

// ENUM-DECL-LABEL: enum class Color : uint32_t {
// ENUM-DECL-NEXT:    Red = 0,
// ENUM-DECL-NEXT:    Green = 1,
// ENUM-DECL-NEXT:    Blue = 4,
// ENUM-DECL-NEXT:  };

// ENUM-DEF-LABEL: ::llvm::StringRef stringifyColor(Color val) {
// ENUM-DEF:         case Color::Red: return "red";
// ENUM-DEF-NEXT:    case Color::Green: return "green";
// ENUM-DEF-NEXT:    case Color::Blue: return "blu";

// OP-DECL-LABEL: struct Properties {
// OP-DECL:         using attrTy = ::test::ColorAttr;
// OP-DECL:         using propTy = ::test::Color;
// OP-DECL:         using defaultPropTy = ::test::Color;
// OP-DECL-NEXT:    defaultPropTy defaultProp = ::test::Color::Blue;

// OP-DECL-LABEL: class Op :
// OP-DECL:         ::test::Color getProp() {
// OP-DECL:         ::test::Color getDefaultProp() {
// OP-DECL:         ::test::Color getAttr();
// OP-DECL:         static void build(::mlir::OpBuilder &odsBuilder, ::mlir::OperationState &odsState, ::test::Color attr, ::test::Color prop, /*optional*/::test::Color defaultProp = ::test::Color::Blue);

// The property constraints check all the shared cases.
// OP-DEF:        if (!(((prop == ::test::Color::Red)) || ((prop == ::test::Color::Green)) || ((prop == ::test::Color::Blue))))
// OP-DEF:        return emitError() << "property '" << propName
// OP-DEF-NEXT:       << "' failed to satisfy constraint: color";

// The attribute is checked by its type, the properties by their cases.
// OP-DEF-LABEL: ::llvm::LogicalResult OpAdaptor::verify(::mlir::Location loc) {
// OP-DEF:         property 'prop' failed to satisfy constraint: color
// OP-DEF:         property 'defaultProp' failed to satisfy constraint: color
// OP-DEF:         ::llvm::isa<::test::ColorAttr>(tblgen_attr)

// The properties are stored in bytecode as their raw values.
// OP-DEF:        writer.writeVarInt(static_cast<uint64_t>(propStorage));
// OP-DEF:        writer.writeVarInt(static_cast<uint64_t>(propStorage));

// The cases are listed even though they have no description.
// DOC-LABEL: ### ColorAttr
// DOC:       Enum cases:
// DOC-NEXT:  * red (`Red`)
// DOC-NEXT:  * green (`Green`)
// DOC-NEXT:  * blu (`Blue`)
