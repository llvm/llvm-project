// RUN: mlir-tblgen -gen-op-defs -I %S/../../include %s | FileCheck %s

include "mlir/IR/OpBase.td"

def Test_Dialect : Dialect {
  let name = "test";
}

class NS_Op<string mnemonic, list<Trait> traits = []> :
    Op<Test_Dialect, mnemonic, traits>;

/// Test unique'ing of type, attribute, property, successor, and region constraints.

def ATypePred : CPred<"typePred($_self, $_op)">;
def AType : Type<ATypePred, "a type">;
def OtherType : Type<ATypePred, "another type">;

def AnAttrPred : CPred<"attrPred($_self, $_op)">;
def AnAttr : Attr<AnAttrPred, "an attribute (got {{reformat($_self)}})">;
def OtherAttr : Attr<AnAttrPred, "another attribute {{reformat($_self)}}">;
def NoOpAttrPred : CPred<"attrPredNoOp($_self)">;
def NoOpAttr : Attr<NoOpAttrPred, "a standalone attribute">;

def APropPred : CPred<"propPred($_self, $_op)">;
def AProp : ConfinedProp<I64Prop, APropPred, "a property (got {{reformat($_self)}})">;
def OtherProp : ConfinedProp<I64Prop, APropPred, "another property {{reformat($_self)}}">;
def NoOpPropPred : CPred<"propPredNoOp($_self)">;
def NoOpProp : ConfinedProp<I64Prop, NoOpPropPred, "a standalone property">;

def ASuccessorPred : CPred<"successorPred($_self, $_op)">;
def ASuccessor : Successor<ASuccessorPred, "a successor">;
def OtherSuccessor : Successor<ASuccessorPred, "another successor">;

def ARegionPred : CPred<"regionPred($_self, $_op)">;
def ARegion : Region<ARegionPred, "a region ({{find(foo)}})">;
def OtherRegion : Region<ARegionPred, "another region">;

// OpA and OpB have the same type, attribute, property, successor, and region
// constraints.

def OpA : NS_Op<"op_a"> {
  let arguments = (ins AType:$a, AnAttr:$b, AProp:$p);
  let results = (outs AType:$ret);
  let successors = (successor ASuccessor:$c);
  let regions = (region ARegion:$d);
}

def OpB : NS_Op<"op_b"> {
  let arguments = (ins AType:$a, AnAttr:$b, AProp:$p);
  let successors = (successor ASuccessor:$c);
  let regions = (region ARegion:$d);
}

// OpC has the same type, attribute, property, successor, and region predicates
// but has different descriptions for them.

def OpC : NS_Op<"op_c"> {
  let arguments = (ins OtherType:$a, OtherAttr:$b, OtherProp:$p);
  let results = (outs OtherType:$ret);
  let successors = (successor OtherSuccessor:$c);
  let regions = (region OtherRegion:$d);
}

def OpD : NS_Op<"op_d"> {
  let arguments = (ins NoOpAttr:$a, NoOpProp:$p);
}

/// Test that a type contraint was generated.
// CHECK:    static ::llvm::LogicalResult [[$A_TYPE_CONSTRAINT:__mlir_ods_local_type_constraint.*]](
// CHECK:      if (!((typePred(type, *op)))) {
// CHECK-NEXT:   return op->emitOpError(valueKind) << " #" << valueIndex
// CHECK-NEXT:       << " must be a type, but got " << type;

/// Test that duplicate type constraint was not generated.
// CHECK-NOT:        << " must be a type, but got " << type;

/// Test that a type constraint with a different description was generated.
// CHECK:    static ::llvm::LogicalResult [[$O_TYPE_CONSTRAINT:__mlir_ods_local_type_constraint.*]](
// CHECK:      if (!((typePred(type, *op)))) {
// CHECK-NEXT:   return op->emitOpError(valueKind) << " #" << valueIndex
// CHECK-NEXT:       << " must be another type, but got " << type;

/// Test that an attribute constraint referencing $_op only generates the
/// overload taking op.
// CHECK:    static ::llvm::LogicalResult [[$A_ATTR_CONSTRAINT:__mlir_ods_local_attr_constraint.*]](
// CHECK-NEXT: ::mlir::Operation *op, ::mlir::Attribute attr, ::llvm::StringRef attrName) {
// CHECK-NEXT: if (attr && !((attrPred(attr, *op))))
// CHECK-NEXT:   return op->emitOpError() << "attribute '" << attrName
// CHECK-NEXT:       << "' failed to satisfy constraint: an attribute (got " << reformat(attr) << ")";

/// Test that duplicate attribute constraint was not generated.
// CHECK-NOT:        << "' failed to satisfy constraint: an attribute

/// Test that an attribute constraint with a different description was generated.
// CHECK:    static ::llvm::LogicalResult [[$O_ATTR_CONSTRAINT:__mlir_ods_local_attr_constraint.*]](
// CHECK-NEXT: ::mlir::Operation *op, ::mlir::Attribute attr, ::llvm::StringRef attrName) {
// CHECK-NEXT: if (attr && !((attrPred(attr, *op))))
// CHECK-NEXT:   return op->emitOpError() << "attribute '" << attrName
// CHECK-NEXT:       << "' failed to satisfy constraint: another attribute " << reformat(attr) << "";

/// Test that an attribute constraint without $_op generates both overloads.
// CHECK:    static ::llvm::LogicalResult [[$NO_OP_ATTR_CONSTRAINT:__mlir_ods_local_attr_constraint.*]](
// CHECK-NEXT: ::mlir::Attribute attr, ::llvm::StringRef attrName, llvm::function_ref<::mlir::InFlightDiagnostic()> emitError) {
// CHECK-NEXT: if (attr && !((attrPredNoOp(attr))))
// CHECK-NEXT:   return emitError() << "attribute '" << attrName
// CHECK-NEXT:       << "' failed to satisfy constraint: a standalone attribute";
// CHECK:    static ::llvm::LogicalResult [[$NO_OP_ATTR_CONSTRAINT]](
// CHECK-NEXT: ::mlir::Operation *op, ::mlir::Attribute attr, ::llvm::StringRef attrName) {

/// Test that a property constraint referencing $_op only generates the
/// overload taking op.
// CHECK:    static ::llvm::LogicalResult [[$A_PROP_CONSTRAINT:__mlir_ods_local_prop_constraint.*]](
// CHECK-NEXT: ::mlir::Operation *op, int64_t prop, ::llvm::StringRef propName) {
// CHECK-NEXT: if (!((propPred(prop, *op))))
// CHECK-NEXT:   return op->emitOpError() << "property '" << propName
// CHECK-NEXT:       << "' failed to satisfy constraint: a property (got " << reformat(prop) << ")";

/// Test that duplicate property constraint was not generated.
// CHECK-NOT:        << "' failed to satisfy constraint: a property

/// Test that a property constraint with a different description was generated.
// CHECK:    static ::llvm::LogicalResult [[$O_PROP_CONSTRAINT:__mlir_ods_local_prop_constraint.*]](
// CHECK-NEXT: ::mlir::Operation *op, int64_t prop, ::llvm::StringRef propName) {
// CHECK-NEXT: if (!((propPred(prop, *op))))
// CHECK-NEXT:   return op->emitOpError() << "property '" << propName
// CHECK-NEXT:       << "' failed to satisfy constraint: another property " << reformat(prop) << "";

/// Test that a property constraint without $_op also generates only the
/// overload taking op.
// CHECK:    static ::llvm::LogicalResult [[$NO_OP_PROP_CONSTRAINT:__mlir_ods_local_prop_constraint.*]](
// CHECK-NEXT: ::mlir::Operation *op, int64_t prop, ::llvm::StringRef propName) {
// CHECK-NEXT: if (!((propPredNoOp(prop))))
// CHECK-NEXT:   return op->emitOpError() << "property '" << propName
// CHECK-NEXT:       << "' failed to satisfy constraint: a standalone property";
// CHECK-NOT:    static ::llvm::LogicalResult [[$NO_OP_PROP_CONSTRAINT]](

/// Test that a successor contraint was generated.
// CHECK:    static ::llvm::LogicalResult [[$A_SUCCESSOR_CONSTRAINT:__mlir_ods_local_successor_constraint.*]](
// CHECK:      if (!((successorPred(successor, *op)))) {
// CHECK-NEXT:   return op->emitOpError("successor #") << successorIndex << " ('"
// CHECK-NEXT:       << successorName << "') failed to verify constraint: a successor";

/// Test that duplicate successor constraint was not generated.
// CHECK-NOT:        << successorName << "') failed to verify constraint: a successor";

/// Test that a successor constraint with a different description was generated.
// CHECK:    static ::llvm::LogicalResult [[$O_SUCCESSOR_CONSTRAINT:__mlir_ods_local_successor_constraint.*]](
// CHECK:      if (!((successorPred(successor, *op)))) {
// CHECK-NEXT:   return op->emitOpError("successor #") << successorIndex << " ('"
// CHECK-NEXT:       << successorName << "') failed to verify constraint: another successor";

/// Test that a region contraint was generated.
// CHECK:    static ::llvm::LogicalResult [[$A_REGION_CONSTRAINT:__mlir_ods_local_region_constraint.*]](
// CHECK:      if (!((regionPred(region, *op)))) {
// CHECK-NEXT:   return op->emitOpError("region #") << regionIndex
// CHECK-NEXT:       << (regionName.empty() ? " " : " ('" + regionName + "') ")
// CHECK-NEXT:       << "failed to verify constraint: a region (" << find(foo) << ")";

/// Test that duplicate region constraint was not generated.
// CHECK-NOT:        << "failed to verify constraint: a region";

/// Test that a region constraint with a different description was generated.
// CHECK:    static ::llvm::LogicalResult [[$O_REGION_CONSTRAINT:__mlir_ods_local_region_constraint.*]](
// CHECK:      if (!((regionPred(region, *op)))) {
// CHECK-NEXT:   return op->emitOpError("region #") << regionIndex
// CHECK-NEXT:       << (regionName.empty() ? " " : " ('" + regionName + "') ")
// CHECK-NEXT:       << "failed to verify constraint: another region";

/// Test that the uniqued constraints are being used.
// CHECK-LABEL: OpA::verifyInvariantsImpl
// CHECK:         int64_t [[$P_PROP:.*p]] = this->getP();
// CHECK:         if (::mlir::failed([[$A_PROP_CONSTRAINT]](*this, [[$P_PROP]], "p")))
// CHECK-NEXT:      return ::mlir::failure();
// CHECK:         auto [[$B_ATTR:.*b]] = getProperties().b;
// CHECK:         if (::mlir::failed([[$A_ATTR_CONSTRAINT]](*this, [[$B_ATTR]], "b")))
// CHECK-NEXT:      return ::mlir::failure();
// CHECK:         auto [[$A_VALUE_GROUP:.*]] = getODSOperands(0);
// CHECK:         for (auto [[$A_VALUE:.*]] : [[$A_VALUE_GROUP]])
// CHECK-NEXT:      if (::mlir::failed([[$A_TYPE_CONSTRAINT]](*this, [[$A_VALUE]].getType(), "operand", index++)))
// CHECK-NEXT:        return ::mlir::failure();
// CHECK:         auto [[$RET_VALUE_GROUP:.*]] = getODSResults(0);
// CHECK:         for (auto [[$RET_VALUE:.*]] : [[$RET_VALUE_GROUP]])
// CHECK-NEXT:      if (::mlir::failed([[$A_TYPE_CONSTRAINT]](*this, [[$RET_VALUE]].getType(), "result", index++)))
// CHECK-NEXT:        return ::mlir::failure();
// CHECK:         for (auto &region : ::llvm::MutableArrayRef((*this)->getRegion(0)))
// CHECK-NEXT:      if (::mlir::failed([[$A_REGION_CONSTRAINT]](*this, region, "d", index++)))
// CHECK-NEXT:        return ::mlir::failure();
// CHECK:         if (::mlir::failed([[$A_SUCCESSOR_CONSTRAINT]](*this, getC(), "c", index++)))
// CHECK-NEXT:        return ::mlir::failure();

/// Test that the op with the same predicates but different with descriptions
/// uses the different constraints.
// CHECK-LABEL: OpC::verifyInvariantsImpl
// CHECK:         int64_t [[$P_PROP:.*p]] = this->getP();
// CHECK:         if (::mlir::failed([[$O_PROP_CONSTRAINT]](*this, [[$P_PROP]], "p")))
// CHECK-NEXT:      return ::mlir::failure();
// CHECK:         auto [[$B_ATTR:.*b]] = getProperties().b;
// CHECK:         if (::mlir::failed([[$O_ATTR_CONSTRAINT]](*this, [[$B_ATTR]], "b")))
// CHECK-NEXT:      return ::mlir::failure();
// CHECK:         auto [[$A_VALUE_GROUP:.*]] = getODSOperands(0);
// CHECK:         for (auto [[$A_VALUE:.*]] : [[$A_VALUE_GROUP]])
// CHECK-NEXT:      if (::mlir::failed([[$O_TYPE_CONSTRAINT]](*this, [[$A_VALUE]].getType(), "operand", index++)))
// CHECK-NEXT:        return ::mlir::failure();
// CHECK:         auto [[$RET_VALUE_GROUP:.*]] = getODSResults(0);
// CHECK:         for (auto [[$RET_VALUE:.*]] : [[$RET_VALUE_GROUP]])
// CHECK-NEXT:      if (::mlir::failed([[$O_TYPE_CONSTRAINT]](*this, [[$RET_VALUE]].getType(), "result", index++)))
// CHECK-NEXT:        return ::mlir::failure();
// CHECK:         for (auto &region : ::llvm::MutableArrayRef((*this)->getRegion(0)))
// CHECK-NEXT:      if (::mlir::failed([[$O_REGION_CONSTRAINT]](*this, region, "d", index++)))
// CHECK-NEXT:        return ::mlir::failure();
// CHECK:         if (::mlir::failed([[$O_SUCCESSOR_CONSTRAINT]](*this, getC(), "c", index++)))
// CHECK-NEXT:        return ::mlir::failure();
