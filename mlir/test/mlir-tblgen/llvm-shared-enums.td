// RUN: mlir-tblgen -gen-enum-decls -I %S/../../include -I %S/../../../llvm/include %s \
// RUN:   | FileCheck %s --check-prefix=ENUM-DECL
// RUN: mlir-tblgen -gen-enum-defs -I %S/../../include -I %S/../../../llvm/include %s \
// RUN:   | FileCheck %s --check-prefix=ENUM-DEF
// RUN: mlir-tblgen -gen-op-decls -I %S/../../include -I %S/../../../llvm/include %s \
// RUN:   | FileCheck %s --check-prefix=OP-DECL
// RUN: mlir-tblgen -gen-op-defs -I %S/../../include -I %S/../../../llvm/include %s \
// RUN:   | FileCheck %s --check-prefix=OP-DEF

// Check that the cases of an enum shared with LLVM can be used for an MLIR
// enum attribute (EnumAttr) as well as for an enum property (EnumProp).

include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/Properties.td"
include "llvm/IR/SharedEnum.td"

// The shared cases, as they would be defined in a <Target>Enums.td file. Blue
// has a sparse value and a custom spelling.
class TestColorCase<string name, int value, string asmName = !tolower(name)>
    : LLVMEnumCase<name, value, asmName>;
def ColorRed : TestColorCase<"Red", 0>;
def ColorGreen : TestColorCase<"Green", 1>;
def ColorBlue : TestColorCase<"Blue", 4, "blu">;
defvar TestColors = [ColorRed, ColorGreen, ColorBlue];

def Test_Dialect : Dialect {
  let name = "test";
  let cppNamespace = "::test";
}

def Test_ColorAttr : I32EnumAttr<"ColorAttrKind", "color attribute",
    !foreach(c, TestColors, I32EnumAttrCase<c.Name, c.Value, c.AsmName>)> {
  let cppNamespace = "::test";
}

def Test_Color : I32Enum<"Color", "color",
    !foreach(c, TestColors, I32EnumCase<c.Name, c.Value, c.AsmName>)> {
  let cppNamespace = "::test";
}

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

// ENUM-DECL-LABEL: enum class ColorAttrKind : uint32_t {
// ENUM-DECL-NEXT:    Red = 0,
// ENUM-DECL-NEXT:    Green = 1,
// ENUM-DECL-NEXT:    Blue = 4,
// ENUM-DECL-NEXT:  };
// ENUM-DECL:       class ColorAttrKindAttr : public ::mlir::IntegerAttr {

// ENUM-DEF-LABEL: ::llvm::StringRef stringifyColor(Color val) {
// ENUM-DEF:         case Color::Red: return "red";
// ENUM-DEF-NEXT:    case Color::Green: return "green";
// ENUM-DEF-NEXT:    case Color::Blue: return "blu";

// ENUM-DEF-LABEL: ::llvm::StringRef stringifyColorAttrKind(ColorAttrKind val) {
// ENUM-DEF:         case ColorAttrKind::Red: return "red";
// ENUM-DEF-NEXT:    case ColorAttrKind::Green: return "green";
// ENUM-DEF-NEXT:    case ColorAttrKind::Blue: return "blu";

// OP-DECL-LABEL: struct Properties {
// OP-DECL:         using attrTy = ::test::ColorAttrKindAttr;
// OP-DECL:         using propTy = ::test::Color;
// OP-DECL:         using defaultPropTy = ::test::Color;
// OP-DECL-NEXT:    defaultPropTy defaultProp = ::test::Color::Blue;

// OP-DECL-LABEL: class Op :
// OP-DECL:         ::test::Color getProp() {
// OP-DECL:         ::test::Color getDefaultProp() {
// OP-DECL:         ::test::ColorAttrKind getAttr();
// OP-DECL:         static void build(::mlir::OpBuilder &odsBuilder, ::mlir::OperationState &odsState, ::test::ColorAttrKind attr, ::test::Color prop, /*optional*/::test::Color defaultProp = ::test::Color::Blue);

// The property constraints check all the shared cases.
// OP-DEF:        if (!(((prop == ::test::Color::Red)) || ((prop == ::test::Color::Green)) || ((prop == ::test::Color::Blue))))
// OP-DEF:        return emitError() << "property '" << propName
// OP-DEF-NEXT:       << "' failed to satisfy constraint: color";

// The attribute is checked by its type, the properties by their cases.
// OP-DEF-LABEL: ::llvm::LogicalResult OpAdaptor::verify(::mlir::Location loc) {
// OP-DEF:         property 'prop' failed to satisfy constraint: color
// OP-DEF:         property 'defaultProp' failed to satisfy constraint: color
// OP-DEF:         ::llvm::isa<::test::ColorAttrKindAttr>(tblgen_attr)

// The properties are stored in bytecode as their raw values.
// OP-DEF:        writer.writeVarInt(static_cast<uint64_t>(propStorage));
// OP-DEF:        writer.writeVarInt(static_cast<uint64_t>(propStorage));
