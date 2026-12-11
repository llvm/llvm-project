add_mlir_dialect_library(MLIRTosaTransforms
  TosaAttachTarget.cpp
  TosaArithConstantToConst.cpp
  TosaConvertIntegerTypeToSignless.cpp
  TosaDowngrade1p1To1p0.cpp
  TosaDecomposeTransposeConv.cpp
  TosaDecomposeDepthwise.cpp
  TosaFolders.cpp
  TosaGatherScatterHardening.cpp
  TosaInferShapes.cpp
  TosaLayerwiseConstantFoldPass.cpp
  TosaMakeBroadcastable.cpp
  TosaOptionalDecompositions.cpp
  TosaReduceReshapes.cpp
  TosaReduceTransposes.cpp
  TosaSinkMatmulReshapes.cpp
  TosaTypeConverters.cpp
  TosaProfileCompliance.cpp
  TosaValidation.cpp
  TosaNarrowTypes.cpp
  TosaConvertIntegerTypesBitwidth.cpp
  TosaInputShape.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/Tosa/Transforms

  DEPENDS
  MLIRTosaPassIncGen

  LINK_LIBS PUBLIC
  MLIRFuncDialect
  MLIRPass
  MLIRTosaDialect
  MLIRTransformUtils
  MLIRFuncTransforms
  )
