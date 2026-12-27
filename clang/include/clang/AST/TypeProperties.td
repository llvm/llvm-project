//==--- TypeProperties.td - Type property definitions ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

include "clang/AST/PropertiesBase.td"
include "clang/Basic/TypeNodes.td"

let Class = ComplexType in {
  def : Property<"elementType", QualType> {
    let Read = [{ node->getElementType() }];
  }

  def : Creator<[{ return ctx.getComplexType(elementType); }]>;
}

let Class = PointerType in {
  def : Property<"pointeeType", QualType> {
    let Read = [{ node->getPointeeType() }];
  }

  def : Creator<[{ return ctx.getPointerType(pointeeType); }]>;
}

let Class = CountAttributedType in {
  def : Property<"WrappedTy", QualType> {
    let Read = [{ node->desugar() }];
  }
  def : Property<"CountExpr", ExprRef> {
    let Read = [{ node->getCountExpr() }];
  }
  def : Property<"CountInBytes", Bool> {
    let Read = [{ node->isCountInBytes() }];
  }
  def : Property<"OrNull", Bool> {
    let Read = [{ node->isOrNull() }];
  }
  def : Property<"CoupledDecls", Array<TypeCoupledDeclRefInfo>> {
    let Read = [{ node->getCoupledDecls() }];
  }
  def : Creator<[{ return ctx.getCountAttributedType(WrappedTy, CountExpr, CountInBytes, OrNull, CoupledDecls); }]>;
}

let Class = LateParsedAttrType in {
  // Note: LateParsedAttrType is a transient placeholder type that should
  // normally be replaced before serialization. So this won't be serialized.
  def : Creator<[{ (void)ctx; llvm_unreachable("unreachable for serialization"); }]>;
}

let Class = AdjustedType in {
  def : Property<"originalType", QualType> {
    let Read = [{ node->getOriginalType() }];
  }
  def : Property<"adjustedType", QualType> {
    let Read = [{ node->getAdjustedType() }];
  }

  def : Creator<[{ return ctx.getAdjustedType(originalType, adjustedType); }]>;
}

let Class = DecayedType in {
  def : Override {
    // We don't need to serialize the adjusted type because we can always
    // derive it by decaying the original type.
    let IgnoredProperties = [ "adjustedType" ];
  }

  def : Creator<[{ return ctx.getAdjustedParameterType(originalType); }]>;
}

let Class = BlockPointerType in {
  def : Property<"pointeeType", QualType> {
    let Read = [{ node->getPointeeType() }];
  }

  def : Creator<[{ return ctx.getBlockPointerType(pointeeType); }]>;
}

let Class = BorrowType in {
  def : Property<"pointeeType", QualType> {
    let Read = [{ node->getPointeeType() }];
  }

  def : Creator<[{ return ctx.getBorrowType(pointeeType); }]>;
}

let Class = SafeCxxSliceType in {
  def : Property<"elementType", QualType> {
    let Read = [{ node->getElementType() }];
  }

  def : Creator<[{ return ctx.getSafeCxxSliceType(elementType); }]>;
}

let Class = ReferenceType in {
  def : Property<"pointeeTypeAsWritten", QualType> {
    let Read = [{ node->getPointeeTypeAsWritten() }];
  }
}

let Class = LValueReferenceType in {
  def : Property<"isSpelledAsLValue", Bool> {
    let Read = [{ node->isSpelledAsLValue() }];
  }

  def : Creator<[{
    return ctx.getLValueReferenceType(pointeeTypeAsWritten,
                                      isSpelledAsLValue);
  }]>;
}

let Class = RValueReferenceType in {
  def : Creator<[{
    return ctx.getRValueReferenceType(pointeeTypeAsWritten);
  }]>;
}

let Class = MemberPointerType in {
  def : Property<"pointeeType", QualType> {
    let Read = [{ node->getPointeeType() }];
  }
  def : Property<"Qualifier", NestedNameSpecifier> {
    let Read = [{ node->getQualifier() }];
  }
  def : Property<"Cls", DeclRef> {
    let Read = [{ node->getMostRecentCXXRecordDecl() }];
  }

  def : Creator<[{
    return ctx.getMemberPointerType(pointeeType, Qualifier, cast_or_null<CXXRecordDecl>(Cls));
  }]>;
}

let Class = ArrayType in {
  def : Property<"elementType", QualType> {
    let Read = [{ node->getElementType() }];
  }
  def : Property<"sizeModifier", ArraySizeModifier> {
    let Read = [{ node->getSizeModifier() }];
  }
  def : Property<"indexQualifiers", Qualifiers> {
    let Read = [{ Qualifiers::fromCVRMask(node->getIndexTypeCVRQualifiers()) }];
  }
}

let Class = ConstantArrayType in {
  def : Property<"sizeValue", APInt> {
    let Read = [{ node->getSize() }];
  }
  def : Property<"size", ExprRef> {
    let Read = [{ node->getSizeExpr() }];
  }

  def : Creator<[{
    return ctx.getConstantArrayType(elementType, sizeValue, size,
                                    sizeModifier,
                                    indexQualifiers.getCVRQualifiers());
  }]>;
}

let Class = ArrayParameterType in {
  def : Creator<[{ return ctx.getAdjustedParameterType(
                              ctx.getConstantArrayType(elementType,sizeValue,
                                    size,sizeModifier,
                                    indexQualifiers.getCVRQualifiers())); }]>;
}

let Class = IncompleteArrayType in {
  def : Creator<[{
    return ctx.getIncompleteArrayType(elementType, sizeModifier,
                                      indexQualifiers.getCVRQualifiers());
  }]>;
}

let Class = VariableArrayType in {
  def : Property<"size", ExprRef> {
    let Read = [{ node->getSizeExpr() }];
  }

  def : Creator<[{
    return ctx.getVariableArrayType(elementType, size, sizeModifier,
                                    indexQualifiers.getCVRQualifiers());
  }]>;
}

let Class = DependentSizedArrayType in {
  def : Property<"size", ExprRef> { let Read = [{ node->getSizeExpr() }]; }

  def : Creator<[{
    return ctx.getDependentSizedArrayType(elementType, size, sizeModifier,
                                          indexQualifiers.getCVRQualifiers());
  }]>;
}

let Class = VectorType in {
  def : Property<"elementType", QualType> {
    let Read = [{ node->getElementType() }];
  }
  def : Property<"numElements", UInt32> {
    let Read = [{ node->getNumElements() }];
  }
  def : Property<"vectorKind", VectorKind> {
    let Read = [{ node->getVectorKind() }];
  }

  def : Creator<[{
    return ctx.getVectorType(elementType, numElements, vectorKind);
  }]>;
}

let Class = DependentVectorType in {
  def : Property<"elementType", QualType> {
    let Read = [{ node->getElementType() }];
  }
  def : Property<"size", ExprRef> {
    let Read = [{ node->getSizeExpr() }];
  }
  def : Property<"attributeLoc", SourceLocation> {
    let Read = [{ node->getAttributeLoc() }];
  }
  def : Property<"vectorKind", VectorKind> {
    let Read = [{ node->getVectorKind() }];
  }

  def : Creator<[{
    return ctx.getDependentVectorType(elementType, size, attributeLoc,
                                      vectorKind);
  }]>;
}

let Class = ExtVectorType in {
  def : Override {
    let IgnoredProperties = [ "vectorKind" ];
  }

  def : Creator<[{
    return ctx.getExtVectorType(elementType, numElements);
  }]>;
}

let Class = DependentSizedExtVectorType in {
  def : Property<"elementType", QualType> {
    let Read = [{ node->getElementType() }];
  }
  def : Property<"size", ExprRef> {
    let Read = [{ node->getSizeExpr() }];
  }
  def : Property<"attributeLoc", SourceLocation> {
    let Read = [{ node->getAttributeLoc() }];
  }

  def : Creator<[{
    return ctx.getDependentSizedExtVectorType(elementType, size, attributeLoc);
  }]>;
}

let Class = MatrixType in {
  def : Property<"elementType", QualType> {
    let Read = [{ node->getElementType() }];
  }
}

let Class = ConstantMatrixType in {
  def : Property<"numRows", UInt32> {
    let Read = [{ node->getNumRows() }];
  }
  def : Property<"numColumns", UInt32> {
    let Read = [{ node->getNumColumns() }];
  }
  def : Property<"layout", Optional<MatrixLayoutKind>> {
    let Read = [{ node->getLayout() }];
  }

  def : Creator<[{
    return ctx.getConstantMatrixType(elementType, numRows, numColumns, layout);
  }]>;
}

let Class = CooperativeMatrixType in {
  def : Property<"elementType", QualType> {
    let Read = [{ node->getElementType() }];
  }
  def : Property<"scope", UInt32> { let Read = [{ node->getScope() }]; }
  def : Property<"numRows", UInt32> { let Read = [{ node->getNumRows() }]; }
  def : Property<"numColumns", UInt32> {
    let Read = [{ node->getNumColumns() }];
  }
  def : Property<"use", UInt32> { let Read = [{ node->getUse() }]; }

  def : Creator<[{
    return ctx.getCooperativeMatrixType(elementType, scope, numRows, numColumns, use);
  }]>;
}

let Class = DependentSizedMatrixType in {
  def : Property<"rows", ExprRef> {
    let Read = [{ node->getRowExpr() }];
  }
  def : Property<"columns", ExprRef> {
    let Read = [{ node->getColumnExpr() }];
  }
  def : Property<"attributeLoc", SourceLocation> {
    let Read = [{ node->getAttributeLoc() }];
  }

  def : Creator<[{
    return ctx.getDependentSizedMatrixType(elementType, rows, columns, attributeLoc);
  }]>;
}

let Class = FunctionType in {
  def : Property<"returnType", QualType> {
    let Read = [{ node->getReturnType() }];
  }
  def : Property<"noReturn", Bool> {
    let Read = [{ node->getExtInfo().getNoReturn() }];
  }
  def : Property<"hasRegParm", Bool> {
    let Read = [{ node->getExtInfo().getHasRegParm() }];
  }
  def : Property<"regParm", UInt32> {
    let Read = [{ node->getExtInfo().getRegParm() }];
  }
  def : Property<"callingConvention", CallingConv> {
    let Read = [{ node->getExtInfo().getCC() }];
  }
  def : Property<"producesResult", Bool> {
    let Read = [{ node->getExtInfo().getProducesResult() }];
  }
  def : Property<"noCallerSavedRegs", Bool> {
    let Read = [{ node->getExtInfo().getNoCallerSavedRegs() }];
  }
  def : Property<"noCfCheck", Bool> {
    let Read = [{ node->getExtInfo().getNoCfCheck() }];
  }
  def : Property<"cmseNSCall", Bool> {
    let Read = [{ node->getExtInfo().getCmseNSCall() }];
  }
}

let Class = FunctionNoProtoType in {
  def : Creator<[{
    auto extInfo = FunctionType::ExtInfo(noReturn, hasRegParm, regParm,
                                         callingConvention, producesResult,
                                         noCallerSavedRegs, noCfCheck,
                                         cmseNSCall);
    return ctx.getFunctionNoProtoType(returnType, extInfo);
  }]>;
}

let Class = FunctionProtoType in {
  def : Property<"variadic", Bool> {
    let Read = [{ node->isVariadic() }];
  }
  def : Property<"trailingReturn", Bool> {
    let Read = [{ node->hasTrailingReturn() }];
  }
  def : Property<"cfiUncheckedCallee", Bool> {
    let Read = [{ node->hasCFIUncheckedCallee() }];
  }
  def : Property<"safe", Bool> {
    let Read = [{ node->isSafe() }];
  }
  def : Property<"hasSafeCondition", Bool> {
    let Read = [{ node->getSafeCondition() != nullptr }];
  }
  // Written only when present, so that most function types serialize no
  // expression.
  def : Property<"safeCondition", ExprRef> {
    let Conditional = [{ hasSafeCondition }];
    let Read = [{ node->getSafeCondition() }];
  }
  def : Property<"methodQualifiers", Qualifiers> {
    let Read = [{ node->getMethodQuals() }];
  }
  def : Property<"refQualifier", RefQualifierKind> {
    let Read = [{ node->getRefQualifier() }];
  }
  def : Property<"exceptionSpecifier", ExceptionSpecInfo> {
    let Read = [{ node->getExceptionSpecInfo() }];
  }
  def : Property<"parameters", Array<QualType>> {
    let Read = [{ node->getParamTypes() }];
  }
  def : Property<"extParameterInfo", Array<ExtParameterInfo>> {
    let Read = [{ node->hasExtParameterInfos()
                    ? node->getExtParameterInfos()
                    : ArrayRef<FunctionProtoType::ExtParameterInfo>() }];
  }
  def : Property<"AArch64SMEAttributes", UInt32> {
    let Read = [{ node->getAArch64SMEAttributes() }];
  }
  def : Property<"RISCVAttributes", UInt32> {
    let Read = [{ node->getRISCVAttributes() }];
  }
  def : Property<"functionEffects", Array<FunctionEffect>> {
    let Read = [{ node->getFunctionEffectsWithoutConditions() }];
  }
  def : Property<"functionEffectConds", Array<EffectConditionExpr>> {
    let Read = [{ node->getFunctionEffectConditions() }];
  }
  def : Property<"lifetimeInfo", FunctionLifetimeInfoRef> {
    let Read = [{ node->getLifetimeInfo() }];
  }

  def : Creator<[{
    auto extInfo = FunctionType::ExtInfo(noReturn, hasRegParm, regParm,
                                         callingConvention, producesResult,
                                         noCallerSavedRegs, noCfCheck,
                                         cmseNSCall);
    FunctionProtoType::ExtProtoInfo epi;
    epi.ExtInfo = extInfo;
    epi.Variadic = variadic;
    epi.HasTrailingReturn = trailingReturn;
    epi.CFIUncheckedCallee = cfiUncheckedCallee;
    epi.Safe = safe;
    epi.SafeCondition = hasSafeCondition ? *safeCondition : nullptr;
    epi.LifetimeInfo = lifetimeInfo;
    epi.TypeQuals = methodQualifiers;
    epi.RefQualifier = refQualifier;
    epi.ExceptionSpec = exceptionSpecifier;
    epi.ExtParameterInfos =
      extParameterInfo.empty() ? nullptr : extParameterInfo.data();
    epi.AArch64SMEAttributes = AArch64SMEAttributes;
    epi.RISCVAttributes = RISCVAttributes;
    epi.FunctionEffects = FunctionEffectsRef::create(functionEffects, functionEffectConds);
    return ctx.getFunctionType(returnType, parameters, epi);
  }]>;
}

let Class = AtomicType in {
  def : Property<"valueType", QualType> {
    let Read = [{ node->getValueType() }];
  }

  def : Creator<[{
    return ctx.getAtomicType(valueType);
  }]>;
}

let Class = UnresolvedUsingType in {
  def : Property<"IsCanonical", Bool> {
    let Read = [{ node->isCanonicalUnqualified() }];
  }
  def : Property<"Keyword", ElaboratedTypeKeyword> {
    let Conditional = [{ !IsCanonical }];
    let Read = [{ node->getKeyword() }];
  }
  def : Property<"Qualifier", NestedNameSpecifier> {
    let Conditional = [{ !IsCanonical }];
    let Read = [{ node->getQualifier() }];
  }
  def : Property<"D", DeclRef> { let Read = [{ node->getDecl() }]; }
  def : Creator<[{
    auto *UD = cast<UnresolvedUsingTypenameDecl>(D);
    return IsCanonical ? ctx.getCanonicalUnresolvedUsingType(UD) : ctx.getUnresolvedUsingType(*Keyword, *Qualifier, UD);
  }]>;
}

let Class = UsingType in {
  def : Property<"Keyword", ElaboratedTypeKeyword> {
    let Read = [{ node->getKeyword() }];
  }
  def : Property<"Qualifier", NestedNameSpecifier> {
    let Read = [{ node->getQualifier() }];
  }
  def : Property<"D", UsingShadowDeclRef> { let Read = [{ node->getDecl() }]; }
  def : Property<"UnderlyingType", QualType> {
    let Read = [{ node->desugar() }];
  }
  def : Creator<[{
    return ctx.getUsingType(Keyword, Qualifier, D, UnderlyingType);
  }]>;
}

let Class = TypedefType in {
  def : Property<"Keyword", ElaboratedTypeKeyword> {
    let Read = [{ node->getKeyword() }];
  }
  def : Property<"Qualifier", NestedNameSpecifier> {
    let Read = [{ node->getQualifier() }];
  }
  def : Property<"declaration", DeclRef> {
    let Read = [{ node->getDecl() }];
  }
  def : Property<"UnderlyingType", QualType> {
    let Read = [{ node->desugar() }];
  }
  def : Property<"TypeMatchesDecl", Bool> {
    let Read = [{ node->typeMatchesDecl() }];
  }

  def : Creator<[{
    return ctx.getTypedefType(Keyword, Qualifier, cast<TypedefNameDecl>(declaration), UnderlyingType, TypeMatchesDecl);
  }]>;
}

let Class = TypeOfExprType in {
  def : Property<"expression", ExprRef> {
    let Read = [{ node->getUnderlyingExpr() }];
  }

  def : Property<"kind", TypeOfKind> {
    let Read = [{ node->getKind() }];
  }

  def : Creator<[{
    return ctx.getTypeOfExprType(expression, kind);
  }]>;
}

let Class = TypeOfType in {
  def : Property<"unmodifiedType", QualType> {
    let Read = [{ node->getUnmodifiedType() }];
  }

  def : Property<"kind", TypeOfKind> {
    let Read = [{ node->getKind() }];
  }

  def : Creator<[{
    return ctx.getTypeOfType(unmodifiedType, kind);
  }]>;
}

let Class = DecltypeType in {
  def : Property<"underlyingType", QualType> {
    let Read = [{ node->getUnderlyingType() }];
  }
  def : Property<"expression", ExprRef> {
    let Read = [{ node->getUnderlyingExpr() }];
  }

  def : Creator<[{
    return ctx.getDecltypeType(expression, underlyingType);
  }]>;
}

let Class = PackIndexingType in {
  def : Property<"pattern", QualType> {
    let Read = [{ node->getPattern() }];
  }
  def : Property<"indexExpression", ExprRef> {
    let Read = [{ node->getIndexExpr() }];
  }
  def : Property<"isFullySubstituted", Bool> {
    let Read = [{ node->isFullySubstituted() }];
  }
  def : Property<"expansions", Array<QualType>> {
    let Read = [{ node->getExpansions() }];
  }
  def : Property<"index", UnsignedOrNone> {
    let Read = [{ node->getSelectedIndex() }];
  }

  def : Creator<[{
    return ctx.getPackIndexingType(pattern, indexExpression, isFullySubstituted, expansions, index);
  }]>;
}


let Class = UnaryTransformType in {
  def : Property<"baseType", QualType> {
    let Read = [{ node->getBaseType() }];
  }
  def : Property<"underlyingType", QualType> {
    let Read = [{ node->getUnderlyingType() }];
  }
  def : Property<"transform", UnaryTypeTransformKind> {
    let Read = [{ node->getUTTKind() }];
  }

  def : Creator<[{
    return ctx.getUnaryTransformType(baseType, underlyingType, transform);
  }]>;
}

let Class = AutoType in {
  def : Property<"deducedKind", DeducedKind> {
    let Read = [{ node->getDeducedKind() }];
  }
  def : Property<"deducedType", Optional<QualType>> {
    let Read = [{ makeOptionalFromNullable(node->getDeducedType()) }];
  }
  def : Property<"keyword", AutoTypeKeyword> {
    let Read = [{ node->getKeyword() }];
  }
  def : Property<"isConstrained", Bool> {
    let Read = [{ node->isConstrained() }];
  }
  def : Property<"typeConstraintConcept", TemplateName> {
    let Conditional = [{ isConstrained }];
    let Read = [{ node->getTypeConstraintConcept() }];
  }
  def : Property<"typeConstraintArguments", Array<TemplateArgument>> {
    let Read = [{ node->getTypeConstraintArguments() }];
  }

  def : Creator<[{
    return ctx.getAutoType(deducedKind, makeNullableFromOptional(deducedType), keyword,
                           isConstrained ? *typeConstraintConcept : TemplateName(),
                           typeConstraintArguments);
  }]>;
}

let Class = DeducedTemplateSpecializationType in {
  def : Property<"keyword", ElaboratedTypeKeyword> {
    let Read = [{ node->getKeyword() }];
  }
  def : Property<"templateName", TemplateName> {
    let Read = [{ node->getTemplateName() }];
  }
  def : Property<"deducedKind", DeducedKind> {
    let Read = [{ node->getDeducedKind() }];
  }
  def : Property<"deducedType", QualType> {
    let Read = [{ node->getDeducedType() }];
  }

  def : Creator<[{
    return ctx.getDeducedTemplateSpecializationType(deducedKind, deducedType, keyword, templateName);
  }]>;
}

let Class = TagType in {
  def : Property<"IsCanonical", Bool> {
    let Read = [{ node->isCanonicalUnqualified() }];
  }
  def : Property<"Keyword", ElaboratedTypeKeyword> {
    let Conditional = [{ !IsCanonical }];
    let Read = [{ node->getKeyword() }];
  }
  def : Property<"Qualifier", NestedNameSpecifier> {
    let Conditional = [{ !IsCanonical }];
    let Read = [{ node->getQualifier() }];
  }
  def : Property<"TD", TagDeclRef> { let Read = [{ node->getDecl() }]; }
}

let Class = EnumType in {
  def : Property<"OwnsTag", Bool> { let Read = [{ node->isTagOwned() }]; }
  def : Creator<[{
    return IsCanonical ? ctx.getCanonicalTagType(TD) : ctx.getTagType(*Keyword, *Qualifier, TD, OwnsTag);
  }]>;
}
let Class = RecordType in {
  def : Property<"OwnsTag", Bool> { let Read = [{ node->isTagOwned() }]; }
  def : Creator<[{
    return IsCanonical ? ctx.getCanonicalTagType(TD) : ctx.getTagType(*Keyword, *Qualifier, TD, OwnsTag);
  }]>;
}
let Class = InjectedClassNameType in {
  def : Creator<[{
    return IsCanonical ? ctx.getCanonicalTagType(TD) : ctx.getTagType(*Keyword, *Qualifier, TD, /*OwnsTag=*/false);
  }]>;
}

let Class = ParenType in {
  def : Property<"innerType", QualType> {
    let Read = [{ node->getInnerType() }];
  }

  def : Creator<[{
    return ctx.getParenType(innerType);
  }]>;
}

let Class = LifetimeBoundType in {
  def : Property<"underlyingType", QualType> {
    let Read = [{ node->getUnderlyingType() }];
  }
  def : Property<"lifetimeArgs", Array<LifetimeArg>> {
    let Read = [{ node->getLifetimeArgs() }];
  }

  def : Creator<[{
    return ctx.getLifetimeBoundType(underlyingType, lifetimeArgs);
  }]>;
}

let Class = MacroQualifiedType in {
  def : Property<"underlyingType", QualType> {
    let Read = [{ node->getUnderlyingType() }];
  }
  def : Property<"macroIdentifier", Identifier> {
    let Read = [{ node->getMacroIdentifier() }];
  }

  def : Creator<[{
    return ctx.getMacroQualifiedType(underlyingType, macroIdentifier);
  }]>;
}

let Class = AttributedType in {
  def : Property<"modifiedType", QualType> {
    let Read = [{ node->getModifiedType() }];
  }
  def : Property<"equivalentType", QualType> {
    let Read = [{ node->getEquivalentType() }];
  }
  def : Property<"attrKind", AttrKind> {
    let Read = [{ node->getAttrKind() }];
  }
  def : Property<"attribute", Attr> {
    let Read = [{ node->getAttr() }];
  }

  def : Creator<[{
    return ctx.getAttributedType(attrKind, modifiedType,
                                 equivalentType, attribute);
  }]>;
}

let Class = BTFTagAttributedType in {
  def : Property<"attr", BTFTypeTagAttr> {
    let Read = [{ node->getAttr() }];
  }
  def : Property<"wrappedType", QualType> {
    let Read = [{ node->getWrappedType() }];
  }

  def : Creator<[{
    return ctx.getBTFTagAttributedType(attr, wrappedType);
  }]>;
}

let Class = OverflowBehaviorType in {
  def : Property<"behaviorKind", OverflowBehaviorKind> {
    let Read = [{ node->getBehaviorKind() }];
  }
  def : Property<"underlyingType", QualType> {
    let Read = [{ node->getUnderlyingType() }];
  }

  def : Creator<[{
    return ctx.getOverflowBehaviorType(behaviorKind, underlyingType);
  }]>;
}

let Class = HLSLAttributedResourceType in {
  def : Property<"resClass", UInt32> {
    let Read = [{ static_cast<uint32_t>(node->getAttrs().ResourceClass) }];
  }
  def : Property<"resDimension", UInt32> {
    let Read = [{ static_cast<uint32_t>(node->getAttrs().ResourceDimension) }];
  }
  def : Property<"isROV", Bool> {
    let Read = [{ node->getAttrs().IsROV }];
  }
  def : Property<"rawBuffer", Bool> {
    let Read = [{ node->getAttrs().RawBuffer }];
  }
  def : Property<"isCounter", Bool> {
    let Read = [{ node->getAttrs().IsCounter }];
  }
  def : Property<"wrappedTy", QualType> {
    let Read = [{ node->getWrappedType() }];
  }
  def : Property<"containedTy", QualType> {
    let Read = [{ node->getContainedType() }];
  }
  def : Property<"isArray", Bool> {
    let Read = [{ node->getAttrs().IsArray }];
  }
  def : Property<"sampleCountExpr", Optional<ExprRef>> {
    let Read = [{ makeOptionalFromPointer(node->getSampleCountExpr()) }];
  }
  def : Creator<[{
    HLSLAttributedResourceType::Attributes attrs(
        static_cast<llvm::dxil::ResourceClass>(resClass),
        static_cast<llvm::dxil::ResourceDimension>(resDimension), isROV,
        rawBuffer, isCounter, isArray,
        makePointerFromOptional(sampleCountExpr));
    return ctx.getHLSLAttributedResourceType(wrappedTy, containedTy, attrs);
  }]>;
}

let Class = HLSLInlineSpirvType in {
  def : Property<"opcode", UInt32> {
    let Read = [{ node->getOpcode() }];
  }
  def : Property<"size", UInt32> {
    let Read = [{ node->getSize() }];
  }
  def : Property<"alignment", UInt32> {
    let Read = [{ node->getAlignment() }];
  }
  def : Property<"operands", Array<HLSLSpirvOperand>> {
    let Read = [{ node->getOperands() }];
  }
  def : Creator<[{
    return ctx.getHLSLInlineSpirvType(opcode, size, alignment, operands);
  }]>;
}

let Class = DependentAddressSpaceType in {
  def : Property<"pointeeType", QualType> {
    let Read = [{ node->getPointeeType() }];
  }
  def : Property<"addressSpace", ExprRef> {
    let Read = [{ node->getAddrSpaceExpr() }];
  }
  def : Property<"attributeLoc", SourceLocation> {
    let Read = [{ node->getAttributeLoc() }];
  }

  def : Creator<[{
    return ctx.getDependentAddressSpaceType(pointeeType, addressSpace,
                                            attributeLoc);
  }]>;
}

let Class = TemplateSpecializationType in {
  def : Property<"keyword", ElaboratedTypeKeyword> {
    let Read = [{ node->getKeyword() }];
  }
  def : Property<"templateName", TemplateName> {
    let Read = [{ node->getTemplateName() }];
  }
  def : Property<"args", Array<TemplateArgument>> {
    let Read = [{ node->template_arguments() }];
  }
  def : Property<"UnderlyingType", QualType> {
    let Read = [{ node->isCanonicalUnqualified() ? QualType() :
                                                   node->desugar() }];
  }

  def : Creator<[{
    return ctx.getTemplateSpecializationType(keyword, templateName, args, {}, UnderlyingType);
  }]>;
}

let Class = TemplateTypeParmType in {
  def : Property<"depth", UInt32> {
    let Read = [{ node->getDepth() }];
  }
  def : Property<"index", UInt32> {
    let Read = [{ node->getIndex() }];
  }
  def : Property<"isParameterPack", Bool> {
    let Read = [{ node->isParameterPack() }];
  }
  def : Property<"declaration", Optional<TemplateTypeParmDeclRef>> {
    let Read = [{ makeOptionalFromPointer(
                    const_cast<const TemplateTypeParmDecl*>(node->getDecl())) }];
  }

  def : Creator<[{
    return ctx.getTemplateTypeParmType(depth, index, isParameterPack,
                                       makePointerFromOptional(declaration));
  }]>;
}

let Class = SubstTemplateTypeParmType in {
  def : Property<"replacementType", QualType> {
    let Read = [{ node->getReplacementType() }];
  }
  def : Property<"associatedDecl", DeclRef> {
    let Read = [{ node->getAssociatedDecl() }];
  }
  def : Property<"Index", UInt32> {
    let Read = [{ node->getIndex() }];
  }
  def : Property<"PackIndex", UnsignedOrNone> {
    let Read = [{ node->getPackIndex() }];
  }
  def : Property<"Final", Bool> { let Read = [{ node->getFinal() }]; }

  def : Creator<[{
    return ctx.getSubstTemplateTypeParmType(
        replacementType, associatedDecl, Index, PackIndex, Final);
  }]>;
}

let Class = PackExpansionType in {
  def : Property<"pattern", QualType> {
    let Read = [{ node->getPattern() }];
  }
  def : Property<"numExpansions", UnsignedOrNone> {
    let Read = [{ node->getNumExpansions() }];
  }

  def : Creator<[{
    return ctx.getPackExpansionType(pattern, numExpansions,
                                    /*ExpectPackInType*/false);
  }]>;
}

let Class = SubstPackType in {
  def : Property<"replacementPack", TemplateArgument> {
    let Read = [{ node->getArgumentPack() }];
  }
}

let Class = SubstTemplateTypeParmPackType in {
  def : Property<"associatedDecl", DeclRef> {
    let Read = [{ node->getAssociatedDecl() }];
  }
  def : Property<"Index", UInt32> {
    let Read = [{ node->getIndex() }];
  }
  def : Property<"Final", Bool> { let Read = [{ node->getFinal() }]; }

  def : Creator<[{
    return ctx.getSubstTemplateTypeParmPackType(
                        associatedDecl, Index, Final, replacementPack);
  }]>;
}

let Class = SubstBuiltinTemplatePackType in {
  def : Creator<[{
    return ctx.getSubstBuiltinTemplatePack(replacementPack);
  }]>;
}

let Class = BuiltinType in {
  def : Property<"kind", BuiltinTypeKind> {
    let Read = [{ node->getKind() }];
  }

  def : Creator<[{
      switch (kind) {
#define IMAGE_TYPE(IMGTYPE, ID, SINGLETON_ID, ACCESS, SUFFIX) \
      case BuiltinType::ID: return ctx.SINGLETON_ID;
#include "clang/Basic/OpenCLImageTypes.def"

#define EXT_OPAQUE_TYPE(EXTTYPE, ID, EXT) \
      case BuiltinType::ID: return ctx.ID##Ty;
#include "clang/Basic/OpenCLExtensionTypes.def"

#define SVE_TYPE(NAME, ID, SINGLETON_ID) \
      case BuiltinType::ID: return ctx.SINGLETON_ID;
#include "clang/Basic/AArch64ACLETypes.def"

#define PPC_VECTOR_TYPE(NAME, ID, SIZE) \
      case BuiltinType::ID: return ctx.ID##Ty;
#include "clang/Basic/PPCTypes.def"

#define RVV_TYPE(NAME, ID, SINGLETON_ID) \
      case BuiltinType::ID: return ctx.SINGLETON_ID;
#include "clang/Basic/RISCVVTypes.def"

#define WASM_TYPE(NAME, ID, SINGLETON_ID) \
      case BuiltinType::ID: return ctx.SINGLETON_ID;
#include "clang/Basic/WebAssemblyReferenceTypes.def"

#define AMDGPU_TYPE(NAME, ID, SINGLETON_ID, WIDTH, ALIGN) \
      case BuiltinType::ID: return ctx.SINGLETON_ID;
#include "clang/Basic/AMDGPUTypes.def"

#define HLSL_INTANGIBLE_TYPE(NAME, ID, SINGLETON_ID) \
      case BuiltinType::ID: return ctx.SINGLETON_ID;
#include "clang/Basic/HLSLIntangibleTypes.def"

#define HLSL_PACKED_TYPE(NAME, ID, SINGLETON_ID) \
      case BuiltinType::ID: return ctx.SINGLETON_ID;
#include "clang/Basic/HLSLPackedTypes.def"

#define SPIRV_TYPE(NAME, ID, SINGLETON_ID) \
      case BuiltinType::ID: return ctx.SINGLETON_ID;
#include "clang/Basic/SPIRVTypes.def"

#define BUILTIN_TYPE(ID, SINGLETON_ID) \
      case BuiltinType::ID: return ctx.SINGLETON_ID;
#include "clang/AST/BuiltinTypes.def"
      }
      llvm_unreachable("unreachable builtin case");
  }]>;
}

let Class = DependentNameType in {
  def : Property<"keyword", ElaboratedTypeKeyword> {
    let Read = [{ node->getKeyword() }];
  }
  def : Property<"qualifier", NestedNameSpecifier> {
    let Read = [{ node->getQualifier() }];
  }
  def : Property<"name", Identifier> { let Read = [{ node->getIdentifier() }]; }

  def : Creator<[{
    return ctx.getDependentNameType(keyword, qualifier, name);
  }]>;
}

let Class = ObjCObjectType in {
  def : Property<"baseType", QualType> {
    let Read = [{ node->getBaseType() }];
  }
  def : Property<"typeArgsAsWritten", Array<QualType>> {
    let Read = [{ node->getTypeArgsAsWritten() }];
  }
  def : Property<"qualifiers", Array<ObjCProtocolDeclRef>> {
    let Read = [{ node->getProtocols() }];
  }
  def : Property<"isKindOfTypeAsWritten", Bool> {
    let Read = [{ node->isKindOfTypeAsWritten() }];
  }

  def : Creator<[{
    return ctx.getObjCObjectType(baseType, typeArgsAsWritten, qualifiers,
                                 isKindOfTypeAsWritten);
  }]>;
}

let Class = ObjCInterfaceType in {
  // We don't actually want any of the properties of the superclass.
  def : Override {
    let IgnoredProperties = [ "baseType", "typeArgsAsWritten",
                              "qualifiers", "isKindOfTypeAsWritten" ];
  }

  def : Property<"declaration", DeclRef> {
    // FIXME: drilling down to the canonical declaration is what the
    // existing serialization code was doing, but it's not clear why.
    let Read = [{ node->getDecl()->getCanonicalDecl() }];
  }

  def : Creator<[{
    return ctx.getObjCInterfaceType(
             cast<ObjCInterfaceDecl>(declaration->getCanonicalDecl()));
  }]>;
}

let Class = ObjCTypeParamType in {
  def : Property<"declaration", ObjCTypeParamDeclRef> {
    let Read = [{ node->getDecl() }];
  }
  def : Property<"qualifiers", Array<ObjCProtocolDeclRef>> {
    let Read = [{ node->getProtocols() }];
  }

  def : Creator<[{
    return ctx.getObjCTypeParamType(declaration, qualifiers);
  }]>;
}

let Class = ObjCObjectPointerType in {
  def : Property<"pointeeType", QualType> {
    let Read = [{ node->getPointeeType() }];
  }

  def : Creator<[{
    return ctx.getObjCObjectPointerType(pointeeType);
  }]>;
}

let Class = PipeType in {
  def : Property<"elementType", QualType> {
    let Read = [{ node->getElementType() }];
  }
  def : Property<"isReadOnly", Bool> {
    let Read = [{ node->isReadOnly() }];
  }

  def : Creator<[{
    return ctx.getPipeType(elementType, isReadOnly);
  }]>;
}

let Class = BitIntType in {
  def : Property<"isUnsigned", Bool> {
    let Read = [{ node->isUnsigned() }];
  }
  def : Property <"numBits", UInt32> {
    let Read = [{ node->getNumBits() }];
  }

  def : Creator<[{
    return ctx.getBitIntType(isUnsigned, numBits);
  }]>;
}

let Class = DependentBitIntType in {
  def : Property<"isUnsigned", Bool> {
    let Read = [{ node->isUnsigned() }];
  }
  def : Property <"numBitsExpr", ExprRef> {
    let Read = [{ node->getNumBitsExpr() }];
  }
  def : Creator<[{
    return ctx.getDependentBitIntType(isUnsigned, numBitsExpr);
  }]>;
}

let Class = PredefinedSugarType in {
  def : Property<"kind", UInt32> {
    let Read = [{ static_cast<uint32_t>(node->getKind()) }];
  }
  def : Creator<[{
    return ctx.getPredefinedSugarType(static_cast<PredefinedSugarType::Kind>(kind));
  }]>;
}
