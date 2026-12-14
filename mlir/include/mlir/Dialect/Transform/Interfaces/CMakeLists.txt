# Contrary to what the name claims, this only produces the _op_ interface. The
# type interface is produced manually below.
add_mlir_interface(TransformInterfaces)
add_mlir_doc(TransformInterfaces TransformOpInterfaces Dialects/ -gen-op-interface-docs)

set(LLVM_TARGET_DEFINITIONS TransformInterfaces.td)
mlir_tablegen(TransformTypeInterfaces.h.inc -gen-type-interface-decls)
mlir_tablegen(TransformTypeInterfaces.cpp.inc -gen-type-interface-defs)
add_mlir_dialect_tablegen_target(MLIRTransformDialectTypeInterfacesIncGen)
add_mlir_doc(TransformInterfaces TransformTypeInterfaces Dialects/ -gen-type-interface-docs)

mlir_tablegen(TransformAttrInterfaces.h.inc -gen-attr-interface-decls)
mlir_tablegen(TransformAttrInterfaces.cpp.inc -gen-attr-interface-defs)
add_mlir_dialect_tablegen_target(MLIRTransformDialectAttrInterfacesIncGen)
add_mlir_doc(TransformInterfaces TransformAttrInterfaces Dialects/ -gen-attr-interface-docs)

# TransformInterfaces.h includes the generated attribute and type interfaces.
add_dependencies(MLIRTransformInterfacesIncGen
  MLIRTransformDialectAttrInterfacesIncGen
  MLIRTransformDialectTypeInterfacesIncGen)

add_mlir_interface(MatchInterfaces)
add_dependencies(MLIRMatchInterfacesIncGen MLIRTransformInterfacesIncGen)
add_dependencies(mlir-headers MLIRMatchInterfacesIncGen)
add_mlir_doc(MatchInterfaces MatchOpInterfaces Dialects/ -gen-op-interface-docs)

