#ifndef MLIR_INTERFACES_CONVERTTOEMITCPATTERNINTERFACE
#define MLIR_INTERFACES_CONVERTTOEMITCPATTERNINTERFACE

include "mlir/IR/Interfaces.td"

def ConvertToEmitCPatternInterface : DialectInterface<"ConvertToEmitCPatternInterface"> {
  let description = [{}];
  let cppNamespace = "::mlir";
  let cppIncludes = ["mlir/Conversion/ConvertToEmitC/ToEmitCInterface.h"];

  let methods = [
    PureVirtualInterfaceMethod<[{
        Hook for derived dialect interface to provide conversion patterns
        and mark dialect legal for the conversion target.
      }],
      "void", "populateConvertToEmitCConversionPatterns",
      (ins "::mlir::ConversionTarget &":$target, "::mlir::TypeConverter &":$typeConverter,
           "::mlir::RewritePatternSet &":$patterns,
           "::std::optional<bool>":$lowerToCpp)
    >,
    InterfaceMethod<[{
        Populate patterns for a module-scoped conversion. Dialects that need
        module-level includes can enable insertion here.
      }],
      "void", "populateConvertToEmitCConversionPatternsForModule",
      (ins "::mlir::ConversionTarget &":$target, "::mlir::TypeConverter &":$typeConverter,
           "::mlir::RewritePatternSet &":$patterns,
           "::std::optional<bool>":$lowerToCpp),
      [{ populateConvertToEmitCConversionPatterns(target, typeConverter, patterns, lowerToCpp); }]
    >
  ];
}

#endif
