//===- MLIRGen.cpp --------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Tools/PDLL/CodeGen/MLIRGen.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/PDL/IR/PDL.h"
#include "mlir/Dialect/PDL/IR/PDLOps.h"
#include "mlir/Dialect/PDL/IR/PDLTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Tools/PDLL/AST/Context.h"
#include "mlir/Tools/PDLL/AST/Nodes.h"
#include "mlir/Tools/PDLL/AST/Types.h"
#include "mlir/Tools/PDLL/ODS/Context.h"
#include "mlir/Tools/PDLL/ODS/Operation.h"
#include "llvm/ADT/ScopedHashTable.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/SaveAndRestore.h"
#include <cstdint>
#include <optional>

using namespace mlir;
using namespace mlir::pdll;

//===----------------------------------------------------------------------===//
// CodeGen
//===----------------------------------------------------------------------===//

namespace {
class CodeGen {
public:
  CodeGen(MLIRContext *mlirContext, const ast::Context &context,
          const llvm::SourceMgr &sourceMgr)
      : builder(mlirContext), odsContext(context.getODSContext()),
        sourceMgr(sourceMgr) {
    // Make sure that the PDL dialect is loaded.
    mlirContext->loadDialect<pdl::PDLDialect>();
  }

  OwningOpRef<ModuleOp> generate(const ast::Module &module);

private:
  /// Generate an MLIR location from the given source location.
  Location genLoc(llvm::SMLoc loc);
  Location genLoc(llvm::SMRange loc) { return genLoc(loc.Start); }

  /// Generate an MLIR type from the given source type.
  Type genType(ast::Type type);

  /// Generate MLIR for the given AST node.
  void gen(const ast::Node *node);

  /// Emit an error at the given location. Code generation fails once the
  /// module has been generated.
  void emitError(SMRange loc, const Twine &msg);

  //===--------------------------------------------------------------------===//
  // Statements
  //===--------------------------------------------------------------------===//

  void genImpl(const ast::CompoundStmt *stmt);
  void genImpl(const ast::EraseStmt *stmt);
  void genImpl(const ast::LetStmt *stmt);
  void genImpl(const ast::MoveBlockStmt *stmt);
  void genImpl(const ast::ReplaceStmt *stmt);
  void genImpl(const ast::RewriteStmt *stmt);
  void genImpl(const ast::ReturnStmt *stmt);
  void genImpl(const ast::TakeRegionStmt *stmt);

  //===--------------------------------------------------------------------===//
  // Decls
  //===--------------------------------------------------------------------===//

  void genImpl(const ast::UserConstraintDecl *decl);
  void genImpl(const ast::UserRewriteDecl *decl);
  void genImpl(const ast::PatternDecl *decl);

  /// Generate the set of MLIR values defined for the given variable decl, and
  /// apply any attached constraints.
  SmallVector<Value> genVar(const ast::VariableDecl *varDecl);

  /// Generate the value for a variable that does not have an initializer
  /// expression, i.e. create the PDL value based on the type/constraints of the
  /// variable.
  Value genNonInitializerVar(const ast::VariableDecl *varDecl, Location loc);

  /// Apply the constraints of the given variable to `values`, which correspond
  /// to the MLIR values of the variable.
  void applyVarConstraints(const ast::VariableDecl *varDecl, ValueRange values);

  /// Generate the type constraint value attached to `varDecl`, if any.
  Value genVarTypeConstraint(const ast::VariableDecl *varDecl);

  /// Coerce a value to the target PDL type by inserting structural navigation
  /// ops. Coercing !pdl.operation to !pdl.region inserts a pdl::RegionOp
  /// (region 0), and to !pdl.block inserts region + block (block 0). Coercions
  /// of matched values are emitted in the matcher, so that a missing region or
  /// block fails the match instead of the rewrite. `loc` is the location of
  /// the expression that produced `val`, and `isSource` indicates whether the
  /// operand is the source (rather than destination) of the move statement.
  FailureOr<Value> coerceToType(Value val, Type targetType, SMRange loc,
                                bool isSource);

  /// Shared lowering for `take_region` and `move_block` statements.
  template <typename OpTy>
  void genMoveStmt(const ast::Expr *srcExpr, const ast::Expr *destExpr,
                   Type targetType, SMRange stmtLoc);

  //===--------------------------------------------------------------------===//
  // Regions
  //===--------------------------------------------------------------------===//

  /// Record the region structure of the operation expressions within `node`:
  /// which block each nested operation is a child of, and which operation
  /// each block belongs to.
  void collectRegionStructure(const ast::Node *node);

  /// Generate the region, block, and block argument navigation for the regions
  /// of `expr` in a match, followed by the operations nested in its blocks.
  void genRegions(const ast::OperationExpr *expr, Value opVal);

  /// Return the value of the block that `node` (an OperationExpr or a
  /// VariableDecl) is nested in, or null if it isn't a block child. This
  /// generates the operation owning the block if it wasn't generated yet.
  Value genParentBlock(const ast::Node *node, SMRange loc);

  /// Return the value of the given block, generating the operation that owns
  /// it if necessary.
  Value genBlock(const ast::BlockExpr *expr, SMRange loc);
  /// Generate the `pdl.block_arg` or `pdl.block_args` value for `argDecl`,
  /// generating its owning block and operation on demand if necessary.
  Value genBlockArg(const ast::VariableDecl *argDecl, SMRange loc);

  /// Check that the operands of an operation created in place of a replaced
  /// operation are not produced by operations created elsewhere in the
  /// rewrite.
  void checkInPlaceOperands(const ast::OperationExpr *expr,
                            ValueRange operands);

  //===--------------------------------------------------------------------===//
  // Expressions
  //===--------------------------------------------------------------------===//

  Value genSingleExpr(const ast::Expr *expr);
  SmallVector<Value> genExpr(const ast::Expr *expr);
  Value genExprImpl(const ast::AttributeExpr *expr);
  Value genExprImpl(const ast::BlockExpr *expr);
  SmallVector<Value> genExprImpl(const ast::CallExpr *expr);
  SmallVector<Value> genExprImpl(const ast::DeclRefExpr *expr);
  Value genExprImpl(const ast::MemberAccessExpr *expr);
  Value genExprImpl(const ast::OperationExpr *expr);
  Value genExprImpl(const ast::RangeExpr *expr);
  SmallVector<Value> genExprImpl(const ast::TupleExpr *expr);
  Value genExprImpl(const ast::TypeExpr *expr);

  SmallVector<Value> genConstraintCall(const ast::UserConstraintDecl *decl,
                                       Location loc, ValueRange inputs,
                                       bool isNegated = false);
  SmallVector<Value> genRewriteCall(const ast::UserRewriteDecl *decl,
                                    Location loc, ValueRange inputs);
  template <typename PDLOpT, typename T>
  SmallVector<Value> genConstraintOrRewriteCall(const T *decl, Location loc,
                                                ValueRange inputs,
                                                bool isNegated = false);

  //===--------------------------------------------------------------------===//
  // Fields
  //===--------------------------------------------------------------------===//

  /// The MLIR builder used for building the resultant IR.
  OpBuilder builder;

  /// A map from variable declarations to the MLIR equivalent.
  using VariableMapTy =
      llvm::ScopedHashTable<const ast::VariableDecl *, SmallVector<Value>>;
  VariableMapTy variables;

  /// Metadata mapping a block argument declaration to its owning block and
  /// argument index.
  struct BlockArgInfo {
    const ast::BlockExpr *block;
    unsigned index;
  };

  /// The block that each operation nested in a region is a child of. The keys
  /// are OperationExprs and VariableDecls (for `name: Op<...>` children).
  DenseMap<const ast::Node *, const ast::BlockExpr *> parentBlocks;

  /// The operation expression that owns each block expression.
  DenseMap<const ast::BlockExpr *, const ast::OperationExpr *> blockOwners;

  /// The block and index for each block argument variable declaration.
  DenseMap<const ast::VariableDecl *, BlockArgInfo> blockArgs;

  /// The values generated for operation and block expressions. Operations may
  /// be generated before their expression is reached, e.g. to generate a block
  /// that a previously defined operation is nested in.
  using OpExprMapTy = llvm::ScopedHashTable<const ast::OperationExpr *, Value>;
  using BlockExprMapTy = llvm::ScopedHashTable<const ast::BlockExpr *, Value>;
  OpExprMapTy opExprValues;
  BlockExprMapTy blockExprValues;

  /// The operation expressions whose operands, attributes, and result types are
  /// being generated, i.e. whose regions don't exist yet.
  DenseSet<const ast::OperationExpr *> opsBeingBuilt;

  /// The block arguments whose type constraints are currently being generated.
  DenseSet<const ast::VariableDecl *> blockArgsBeingBuilt;

  /// The values generated by `coerceToType`, keyed by input value and target
  /// type.
  DenseMap<std::pair<Value, Type>, Value> coercions;

  /// The operation replaced by the `replace` statement being generated when it
  /// isn't the root of the rewrite. Operations created as part of the
  /// replacement are inserted before it.
  Value replaceAnchor;

  /// The operations created in place of `replaceAnchor`.
  SmallPtrSetImpl<Operation *> *inPlaceOps = nullptr;

  /// Set when an error was emitted during code generation.
  bool hadError = false;

  /// A reference to the ODS context.
  const ods::Context &odsContext;

  /// The source manager of the PDLL ast.
  const llvm::SourceMgr &sourceMgr;
};
} // namespace

OwningOpRef<ModuleOp> CodeGen::generate(const ast::Module &module) {
  OwningOpRef<ModuleOp> mlirModule =
      ModuleOp::create(builder, genLoc(module.getLoc()));
  builder.setInsertionPointToStart(mlirModule->getBody());
  collectRegionStructure(&module);

  // Generate code for each of the decls within the module.
  for (const ast::Decl *decl : module.getChildren())
    gen(decl);

  if (hadError)
    return nullptr;
  return mlirModule;
}

void CodeGen::emitError(SMRange loc, const Twine &msg) {
  mlir::emitError(genLoc(loc)) << msg;
  hadError = true;
}

Location CodeGen::genLoc(llvm::SMLoc loc) {
  unsigned fileID = sourceMgr.FindBufferContainingLoc(loc);

  auto [lineNo, column] = sourceMgr.getLineAndColumn(loc);
  auto *buffer = sourceMgr.getMemoryBuffer(fileID);

  return FileLineColLoc::get(builder.getContext(),
                             buffer->getBufferIdentifier(), lineNo, column);
}

Type CodeGen::genType(ast::Type type) {
  return TypeSwitch<ast::Type, Type>(type)
      .Case([&](ast::AttributeType astType) -> Type {
        return builder.getType<pdl::AttributeType>();
      })
      .Case([&](ast::BlockType astType) -> Type {
        return builder.getType<pdl::BlockType>();
      })
      .Case([&](ast::OperationType astType) -> Type {
        return builder.getType<pdl::OperationType>();
      })
      .Case([&](ast::RegionType astType) -> Type {
        return builder.getType<pdl::RegionType>();
      })
      .Case([&](ast::TypeType astType) -> Type {
        return builder.getType<pdl::TypeType>();
      })
      .Case([&](ast::ValueType astType) -> Type {
        return builder.getType<pdl::ValueType>();
      })
      .Case([&](ast::RangeType astType) -> Type {
        return pdl::RangeType::get(genType(astType.getElementType()));
      });
}

void CodeGen::gen(const ast::Node *node) {
  TypeSwitch<const ast::Node *>(node)
      .Case<const ast::CompoundStmt, const ast::EraseStmt, const ast::LetStmt,
            const ast::MoveBlockStmt, const ast::ReplaceStmt,
            const ast::RewriteStmt, const ast::ReturnStmt,
            const ast::TakeRegionStmt, const ast::UserConstraintDecl,
            const ast::UserRewriteDecl, const ast::PatternDecl>(
          [&](auto derivedNode) { this->genImpl(derivedNode); })
      .Case([&](const ast::Expr *expr) { genExpr(expr); });
}

//===----------------------------------------------------------------------===//
// CodeGen: Statements
//===----------------------------------------------------------------------===//

void CodeGen::genImpl(const ast::CompoundStmt *stmt) {
  VariableMapTy::ScopeTy varScope(variables);
  OpExprMapTy::ScopeTy opScope(opExprValues);
  BlockExprMapTy::ScopeTy blockScope(blockExprValues);
  for (const ast::Stmt *childStmt : stmt->getChildren())
    gen(childStmt);
}

/// If the given builder is nested under a PDL PatternOp, build a rewrite
/// operation and update the builder to nest under it. This is necessary for
/// PDLL operation rewrite statements that are directly nested within a Pattern.
static void checkAndNestUnderRewriteOp(OpBuilder &builder, Value rootExpr,
                                       Location loc) {
  if (isa<pdl::PatternOp>(builder.getInsertionBlock()->getParentOp())) {
    pdl::RewriteOp rewrite =
        pdl::RewriteOp::create(builder, loc, rootExpr, /*name=*/StringAttr(),
                               /*externalArgs=*/ValueRange());
    builder.createBlock(&rewrite.getBodyRegion());
  }
}

void CodeGen::genImpl(const ast::EraseStmt *stmt) {
  OpBuilder::InsertionGuard insertGuard(builder);
  Value rootExpr = genSingleExpr(stmt->getRootOpExpr());
  Location loc = genLoc(stmt->getLoc());

  // Make sure we are nested in a RewriteOp.
  OpBuilder::InsertionGuard guard(builder);
  checkAndNestUnderRewriteOp(builder, rootExpr, loc);
  pdl::EraseOp::create(builder, loc, rootExpr);
}

void CodeGen::genImpl(const ast::LetStmt *stmt) { genVar(stmt->getVarDecl()); }

void CodeGen::genImpl(const ast::ReplaceStmt *stmt) {
  OpBuilder::InsertionGuard insertGuard(builder);
  Value rootExpr = genSingleExpr(stmt->getRootOpExpr());
  Location loc = genLoc(stmt->getLoc());

  // Make sure we are nested in a RewriteOp.
  OpBuilder::InsertionGuard guard(builder);
  checkAndNestUnderRewriteOp(builder, rootExpr, loc);

  // Operations created as part of the replacement are inserted before the
  // replaced operation. The rewriter inserts new operations before the root by
  // default, so no explicit anchor is needed when replacing the root.
  auto rewriteOp = cast<pdl::RewriteOp>(builder.getBlock()->getParentOp());
  SmallPtrSet<Operation *, 4> createdOps;
  llvm::SaveAndRestore<Value> saveAnchor(
      replaceAnchor, rewriteOp.getRoot() == rootExpr ? Value() : rootExpr);
  llvm::SaveAndRestore<SmallPtrSetImpl<Operation *> *> saveCreatedOps(
      inPlaceOps, &createdOps);

  SmallVector<Value> replValues;
  for (ast::Expr *replExpr : stmt->getReplExprs())
    replValues.push_back(genSingleExpr(replExpr));

  // Check to see if the statement has a replacement operation, or a range of
  // replacement values.
  bool usesReplOperation =
      replValues.size() == 1 &&
      isa<pdl::OperationType>(replValues.front().getType());
  pdl::ReplaceOp::create(
      builder, loc, rootExpr, usesReplOperation ? replValues[0] : Value(),
      usesReplOperation ? ValueRange() : ValueRange(replValues));
}

void CodeGen::genImpl(const ast::RewriteStmt *stmt) {
  OpBuilder::InsertionGuard insertGuard(builder);
  Value rootExpr = genSingleExpr(stmt->getRootOpExpr());

  // Make sure we are nested in a RewriteOp.
  OpBuilder::InsertionGuard guard(builder);
  checkAndNestUnderRewriteOp(builder, rootExpr, genLoc(stmt->getLoc()));
  gen(stmt->getRewriteBody());
}

void CodeGen::genImpl(const ast::ReturnStmt *stmt) {
  // ReturnStmt generation is handled by the respective constraint or rewrite
  // parent node.
}

FailureOr<Value> CodeGen::coerceToType(Value val, Type targetType, SMRange loc,
                                       bool isSource) {
  if (val.getType() == targetType)
    return val;

  OpBuilder::InsertionGuard guard(builder);
  Block *insertionBlock = builder.getInsertionBlock();
  auto rewriteOp = dyn_cast<pdl::RewriteOp>(insertionBlock->getParentOp());
  if (rewriteOp && val.getParentRegion() == insertionBlock->getParent()) {
    // Within the rewrite, only region 0 of an operation created with regions
    // can be navigated to, and only as the destination of `take_region`.
    if (isa<pdl::BlockType>(targetType)) {
      emitError(loc, "`move_block` operand must be a matched operation, "
                     "region, or block");
      return failure();
    }
    if (isSource) {
      emitError(loc, "`take_region` source must be a matched operation or "
                     "region");
      return failure();
    }
    auto createdOp = val.getDefiningOp<pdl::OperationOp>();
    if (!createdOp || createdOp.getRegionCount().value_or(0) == 0) {
      emitError(loc, "`take_region` destination must be a matched operation or "
                     "region, or an operation created in the rewrite with a "
                     "region");
      return failure();
    }
  } else if (rewriteOp) {
    // Navigate from matched values in the matcher.
    builder.setInsertionPoint(rewriteOp);
  }

  if (Value coerced = coercions.lookup({val, targetType}))
    return coerced;

  Location mlirLoc = genLoc(loc);
  Value coerced = val;
  if (isa<pdl::OperationType>(coerced.getType())) {
    Type regionTy = builder.getType<pdl::RegionType>();
    Value region = coercions.lookup({val, regionTy});
    if (!region) {
      region = pdl::RegionOp::create(builder, mlirLoc, val, /*index=*/0);
      coercions[{val, regionTy}] = region;
    }
    coerced = region;
  }
  if (isa<pdl::BlockType>(targetType)) {
    Value region = coerced;
    coerced = coercions.lookup({region, targetType});
    if (!coerced) {
      coerced = pdl::BlockOp::create(builder, mlirLoc, region, /*index=*/0);
      coercions[{region, targetType}] = coerced;
    }
  }
  coercions[{val, targetType}] = coerced;
  return coerced;
}

template <typename OpTy>
void CodeGen::genMoveStmt(const ast::Expr *srcExpr, const ast::Expr *destExpr,
                          Type targetType, SMRange stmtLoc) {
  assert(isa<pdl::RewriteOp>(builder.getInsertionBlock()->getParentOp()) &&
         "expected move statement to be nested within a RewriteOp");
  FailureOr<Value> srcVal = coerceToType(genSingleExpr(srcExpr), targetType,
                                         srcExpr->getLoc(), /*isSource=*/true);
  FailureOr<Value> destVal =
      coerceToType(genSingleExpr(destExpr), targetType, destExpr->getLoc(),
                   /*isSource=*/false);

  // Regions and blocks must come from the matcher, except that the destination
  // of `take_region` may be a region of an operation created in the rewrite.
  Region *rewriteBody = builder.getInsertionBlock()->getParent();
  auto checkOperand = [&](FailureOr<Value> value, const ast::Expr *expr,
                          bool isSource) -> bool {
    if (failed(value))
      return false;
    if (value->getParentRegion() != rewriteBody)
      return true;
    if constexpr (std::is_same_v<OpTy, pdl::TakeRegionOp>) {
      if (!isSource && value->getDefiningOp<pdl::RegionOp>())
        return true;
      emitError(expr->getLoc(),
                isSource ? "`take_region` source must be produced in the "
                           "matcher"
                         : "`take_region` destination must be produced in the "
                           "matcher, or be an operation created in the "
                           "rewrite");
    } else {
      emitError(expr->getLoc(),
                "`move_block` operand must be produced in the matcher");
    }
    return false;
  };
  bool srcOk = checkOperand(srcVal, srcExpr, /*isSource=*/true);
  bool destOk = checkOperand(destVal, destExpr, /*isSource=*/false);
  if (srcOk && destOk)
    OpTy::create(builder, genLoc(stmtLoc), *srcVal, *destVal);
}

void CodeGen::genImpl(const ast::TakeRegionStmt *stmt) {
  genMoveStmt<pdl::TakeRegionOp>(stmt->getRegion(), stmt->getDestRegion(),
                                 builder.getType<pdl::RegionType>(),
                                 stmt->getLoc());
}

void CodeGen::genImpl(const ast::MoveBlockStmt *stmt) {
  genMoveStmt<pdl::MoveBlockOp>(stmt->getBlock(), stmt->getDestBlock(),
                                builder.getType<pdl::BlockType>(),
                                stmt->getLoc());
}

//===----------------------------------------------------------------------===//
// CodeGen: Regions
//===----------------------------------------------------------------------===//

void CodeGen::collectRegionStructure(const ast::Node *node) {
  node->walk([&](const ast::Node *child) {
    const auto *opExpr = dyn_cast<ast::OperationExpr>(child);
    if (!opExpr)
      return;
    for (const ast::RegionExpr *region : opExpr->getRegions()) {
      for (const ast::BlockExpr *block : region->getBlocks()) {
        blockOwners[block] = opExpr;
        for (auto [argIdx, argDecl] : llvm::enumerate(block->getArgs()))
          blockArgs[argDecl] = {block, static_cast<unsigned>(argIdx)};
        for (const ast::Expr *blockChild : block->getChildren()) {
          const ast::Node *childOp = ast::BlockExpr::resolveChildOp(blockChild);
          assert(childOp && "expected valid block child operation");
          parentBlocks[childOp] = block;
        }
      }
    }
  });
}

void CodeGen::genRegions(const ast::OperationExpr *expr, Value opVal) {
  Type regionTy = builder.getType<pdl::RegionType>();
  Type blockTy = builder.getType<pdl::BlockType>();
  ArrayRef<ast::RegionExpr *> regions = expr->getRegions();

  // Pass 1: Create all regions and blocks first so that every block handle and
  // label is available when block argument type constraints or nested
  // operations reference sibling blocks.
  for (auto [regionIdx, region] : llvm::enumerate(regions)) {
    // Unconstrained `_` placeholders only enforce that the operation has at
    // least as many regions as written; checking the last region suffices when
    // it is unconstrained, since any later constrained region implies earlier
    // ones exist.
    if (region->isUnconstrained() && regionIdx + 1 < regions.size())
      continue;
    Value regionVal =
        pdl::RegionOp::create(builder, genLoc(region->getLoc()), opVal,
                              regionIdx, /*empty=*/region->isEmpty());
    if (regionIdx == 0)
      coercions.try_emplace({opVal, regionTy}, regionVal);

    for (auto [blockIdx, block] : llvm::enumerate(region->getBlocks())) {
      // An explicit argument list fixes the argument count, or its minimum
      // when it ends with a ValueRange.
      std::optional<unsigned> argCount;
      bool atLeast = false;
      ArrayRef<ast::VariableDecl *> args = block->getArgs();
      if (block->hasExplicitArgs()) {
        atLeast =
            !args.empty() && isa<ast::ValueRangeType>(args.back()->getType());
        argCount = atLeast ? args.size() - 1 : args.size();
        if (atLeast && *argCount == 0) {
          // At least zero arguments is no constraint.
          argCount = std::nullopt;
          atLeast = false;
        }
      }
      Location blockLoc = genLoc(block->getLoc());
      Value blockVal = pdl::BlockOp::create(builder, blockLoc, regionVal,
                                            blockIdx, argCount, atLeast);
      blockExprValues.insert(block, blockVal);
      if (const ast::VariableDecl *labelDecl = block->getLabel())
        variables.insert(labelDecl, {blockVal});
      if (blockIdx == 0) {
        coercions.try_emplace({regionVal, blockTy}, blockVal);
        if (regionIdx == 0)
          coercions.try_emplace({opVal, blockTy}, blockVal);
      }
    }
  }

  // Pass 2: Generate block arguments and their type constraints now that all
  // sibling blocks exist.
  for (const ast::RegionExpr *region : regions)
    for (const ast::BlockExpr *block : region->getBlocks())
      for (const ast::VariableDecl *argDecl : block->getArgs())
        genBlockArg(argDecl, argDecl->getLoc());

  // Pass 3: Generate the nested operations, which pick up their parent block
  // from `blockExprValues`. Operations generated earlier are already nested.
  for (const ast::RegionExpr *region : regions)
    for (const ast::BlockExpr *block : region->getBlocks())
      for (const ast::Expr *child : block->getChildren())
        genSingleExpr(child);
}

Value CodeGen::genParentBlock(const ast::Node *node, SMRange loc) {
  const ast::BlockExpr *block = parentBlocks.lookup(node);
  return block ? genBlock(block, loc) : Value();
}

Value CodeGen::genBlock(const ast::BlockExpr *expr, SMRange loc) {
  if (Value blockVal = blockExprValues.lookup(expr))
    return blockVal;

  const ast::OperationExpr *owner = blockOwners.lookup(expr);
  assert(owner && "expected block to be owned by an operation expression");
  if (opsBeingBuilt.contains(owner)) {
    emitError(loc, "operation is nested within a region of an operation that "
                   "uses it");
    return Value();
  }
  genSingleExpr(owner);
  return blockExprValues.lookup(expr);
}

Value CodeGen::genBlockArg(const ast::VariableDecl *argDecl, SMRange loc) {
  auto it = variables.begin(argDecl);
  if (it != variables.end())
    return it->front();

  auto argIt = blockArgs.find(argDecl);
  assert(argIt != blockArgs.end() && "expected block argument declaration");
  BlockArgInfo info = argIt->second;

  auto makeFallback = [&]() -> Value {
    Type mlirType = genType(argDecl->getType());
    if (isa<ast::ValueRangeType>(argDecl->getType()))
      return pdl::OperandsOp::create(builder, genLoc(loc), mlirType,
                                     /*type=*/Value());
    return pdl::OperandOp::create(builder, genLoc(loc), mlirType,
                                  /*type=*/Value());
  };

  Value blockVal = genBlock(info.block, loc);
  if (!blockVal)
    return makeFallback();

  // Generating the block's owning operation may have already generated this
  // block argument.
  it = variables.begin(argDecl);
  if (it != variables.end())
    return it->front();

  if (!blockArgsBeingBuilt.insert(argDecl).second) {
    emitError(loc,
              "block argument type constraint cyclically references itself");
    return makeFallback();
  }
  Location argLoc = genLoc(argDecl->getLoc());
  Value typeConstraint = genVarTypeConstraint(argDecl);
  blockArgsBeingBuilt.erase(argDecl);

  Value argVal;
  if (isa<ast::ValueRangeType>(argDecl->getType())) {
    argVal = pdl::BlockArgsOp::create(
        builder, argLoc, pdl::RangeType::get(builder.getType<pdl::ValueType>()),
        blockVal, std::optional<unsigned>(info.index), typeConstraint);
  } else {
    argVal = pdl::BlockArgOp::create(builder, argLoc, blockVal, info.index,
                                     typeConstraint);
  }
  variables.insert(argDecl, {argVal});
  applyVarConstraints(argDecl, argVal);
  return argVal;
}

/// Return whether `value` (or any element of a `pdl::RangeOp` producing it) is
/// produced by an operation created in the rewrite outside `inPlaceOps`.
static bool
hasOutOfPlaceProducer(Value value,
                      const SmallPtrSetImpl<Operation *> &inPlaceOps) {
  Operation *defOp = value.getDefiningOp();
  if (!defOp)
    return false;
  if (auto rangeOp = dyn_cast<pdl::RangeOp>(defOp)) {
    return llvm::any_of(rangeOp.getArguments(), [&](Value element) {
      return hasOutOfPlaceProducer(element, inPlaceOps);
    });
  }
  if (auto resultOp = dyn_cast<pdl::ResultOp>(defOp))
    defOp = resultOp.getParent().getDefiningOp();
  else if (auto resultsOp = dyn_cast<pdl::ResultsOp>(defOp))
    defOp = resultsOp.getParent().getDefiningOp();
  if (!isa_and_nonnull<pdl::OperationOp>(defOp) ||
      !isa<pdl::RewriteOp>(defOp->getParentOp()))
    return false;
  return !inPlaceOps.contains(defOp);
}

void CodeGen::checkInPlaceOperands(const ast::OperationExpr *expr,
                                   ValueRange operands) {
  for (auto [operandExpr, operand] : llvm::zip(expr->getOperands(), operands)) {
    if (!hasOutOfPlaceProducer(operand, *inPlaceOps))
      continue;
    emitError(operandExpr->getLoc(),
              "operand is produced by an operation created elsewhere in the "
              "rewrite, which may not dominate the replaced operation that "
              "this operation is inserted before");
  }
}

//===----------------------------------------------------------------------===//
// CodeGen: Decls
//===----------------------------------------------------------------------===//

void CodeGen::genImpl(const ast::UserConstraintDecl *decl) {
  // All PDLL constraints get inlined when called, and the main native
  // constraint declarations doesn't require any MLIR to be generated, only uses
  // of it do.
}

void CodeGen::genImpl(const ast::UserRewriteDecl *decl) {
  // All PDLL rewrites get inlined when called, and the main native
  // rewrite declarations doesn't require any MLIR to be generated, only uses
  // of it do.
}

void CodeGen::genImpl(const ast::PatternDecl *decl) {
  const ast::Name *name = decl->getName();

  // FIXME: Properly model HasBoundedRecursion in PDL so that we don't drop it
  // here.
  pdl::PatternOp pattern = pdl::PatternOp::create(
      builder, genLoc(decl->getLoc()), decl->getBenefit(),
      name ? std::optional<StringRef>(name->getName())
           : std::optional<StringRef>());

  OpBuilder::InsertionGuard savedInsertPoint(builder);
  builder.setInsertionPointToStart(pattern.getBody());
  gen(decl->getBody());
}

SmallVector<Value> CodeGen::genVar(const ast::VariableDecl *varDecl) {
  auto it = variables.begin(varDecl);
  if (it != variables.end())
    return *it;

  if (blockArgs.contains(varDecl))
    return {genBlockArg(varDecl, varDecl->getLoc())};

  // If the variable has an initial value, use that as the base value.
  // Otherwise, generate a value using the constraint list.
  SmallVector<Value> values;
  if (const ast::Expr *initExpr = varDecl->getInitExpr())
    values = genExpr(initExpr);
  else
    values.push_back(genNonInitializerVar(varDecl, genLoc(varDecl->getLoc())));

  // The variable may have been generated while generating its value, e.g. as
  // a child of the operation owning the block it is nested in.
  it = variables.begin(varDecl);
  if (it != variables.end())
    return *it;

  // Apply the constraints of the values of the variable.
  applyVarConstraints(varDecl, values);

  variables.insert(varDecl, values);
  return values;
}

Value CodeGen::genVarTypeConstraint(const ast::VariableDecl *varDecl) {
  for (const ast::ConstraintRef &constraint : varDecl->getConstraints()) {
    Value typeValue =
        TypeSwitch<const ast::Node *, Value>(constraint.constraint)
            .Case<ast::AttrConstraintDecl, ast::ValueConstraintDecl,
                  ast::ValueRangeConstraintDecl>([this](auto *cst) -> Value {
              if (auto *typeConstraintExpr = cst->getTypeExpr())
                return this->genSingleExpr(typeConstraintExpr);
              return Value();
            })
            .Default(Value());
    if (typeValue)
      return typeValue;
  }
  return Value();
}

Value CodeGen::genNonInitializerVar(const ast::VariableDecl *varDecl,
                                    Location loc) {
  // Generate a value based on the type of the variable.
  ast::Type type = varDecl->getType();
  Type mlirType = genType(type);
  if (isa<ast::ValueType>(type))
    return pdl::OperandOp::create(builder, loc, mlirType,
                                  genVarTypeConstraint(varDecl));
  if (isa<ast::TypeType>(type))
    return pdl::TypeOp::create(builder, loc, mlirType, /*type=*/TypeAttr());
  if (isa<ast::AttributeType>(type))
    return pdl::AttributeOp::create(builder, loc,
                                    genVarTypeConstraint(varDecl));
  if (ast::OperationType opType = dyn_cast<ast::OperationType>(type)) {
    // Generating the parent block may generate this variable as one of the
    // children of its block.
    Value parentBlock = genParentBlock(varDecl, varDecl->getLoc());
    auto it = variables.begin(varDecl);
    if (it != variables.end())
      return it->front();

    Value operands = pdl::OperandsOp::create(
        builder, loc, pdl::RangeType::get(builder.getType<pdl::ValueType>()),
        /*type=*/Value());
    Value results = pdl::TypesOp::create(
        builder, loc, pdl::RangeType::get(builder.getType<pdl::TypeType>()),
        /*types=*/ArrayAttr());
    return pdl::OperationOp::create(builder, loc, opType.getName(), operands,
                                    ArrayRef<StringRef>(), ValueRange(),
                                    results, parentBlock);
  }

  if (ast::RangeType rangeTy = dyn_cast<ast::RangeType>(type)) {
    ast::Type eleTy = rangeTy.getElementType();
    if (isa<ast::ValueType>(eleTy))
      return pdl::OperandsOp::create(builder, loc, mlirType,
                                     genVarTypeConstraint(varDecl));
    if (isa<ast::TypeType>(eleTy))
      return pdl::TypesOp::create(builder, loc, mlirType,
                                  /*types=*/ArrayAttr());
  }

  llvm_unreachable("invalid non-initialized variable type");
}

void CodeGen::applyVarConstraints(const ast::VariableDecl *varDecl,
                                  ValueRange values) {
  // Generate calls to any user constraints that were attached via the
  // constraint list.
  for (const ast::ConstraintRef &ref : varDecl->getConstraints())
    if (const auto *userCst = dyn_cast<ast::UserConstraintDecl>(ref.constraint))
      genConstraintCall(userCst, genLoc(ref.referenceLoc), values);
}

//===----------------------------------------------------------------------===//
// CodeGen: Expressions
//===----------------------------------------------------------------------===//

Value CodeGen::genSingleExpr(const ast::Expr *expr) {
  return TypeSwitch<const ast::Expr *, Value>(expr)
      .Case<const ast::AttributeExpr, const ast::BlockExpr,
            const ast::MemberAccessExpr, const ast::OperationExpr,
            const ast::RangeExpr, const ast::TypeExpr>(
          [&](auto derivedNode) { return this->genExprImpl(derivedNode); })
      .Case<const ast::CallExpr, const ast::DeclRefExpr, const ast::TupleExpr>(
          [&](auto derivedNode) {
            return llvm::getSingleElement(this->genExprImpl(derivedNode));
          });
}

SmallVector<Value> CodeGen::genExpr(const ast::Expr *expr) {
  return TypeSwitch<const ast::Expr *, SmallVector<Value>>(expr)
      .Case<const ast::CallExpr, const ast::DeclRefExpr, const ast::TupleExpr>(
          [&](auto derivedNode) { return this->genExprImpl(derivedNode); })
      .Default([&](const ast::Expr *expr) -> SmallVector<Value> {
        return {genSingleExpr(expr)};
      });
}

Value CodeGen::genExprImpl(const ast::AttributeExpr *expr) {
  Attribute attr = parseAttribute(expr->getValue(), builder.getContext());
  assert(attr && "invalid MLIR attribute data");
  return pdl::AttributeOp::create(builder, genLoc(expr->getLoc()), attr);
}

Value CodeGen::genExprImpl(const ast::BlockExpr *expr) {
  return genBlock(expr, expr->getLoc());
}

SmallVector<Value> CodeGen::genExprImpl(const ast::CallExpr *expr) {
  Location loc = genLoc(expr->getLoc());
  SmallVector<Value> arguments;
  for (const ast::Expr *arg : expr->getArguments())
    arguments.push_back(genSingleExpr(arg));

  // Resolve the callable expression of this call.
  auto *callableExpr = dyn_cast<ast::DeclRefExpr>(expr->getCallableExpr());
  assert(callableExpr && "unhandled CallExpr callable");

  // Generate the PDL based on the type of callable.
  const ast::Decl *callable = callableExpr->getDecl();
  if (const auto *decl = dyn_cast<ast::UserConstraintDecl>(callable))
    return genConstraintCall(decl, loc, arguments, expr->getIsNegated());
  if (const auto *decl = dyn_cast<ast::UserRewriteDecl>(callable))
    return genRewriteCall(decl, loc, arguments);
  llvm_unreachable("unhandled CallExpr callable");
}

SmallVector<Value> CodeGen::genExprImpl(const ast::DeclRefExpr *expr) {
  if (const auto *varDecl = dyn_cast<ast::VariableDecl>(expr->getDecl()))
    return genVar(varDecl);
  llvm_unreachable("unknown decl reference expression");
}

Value CodeGen::genExprImpl(const ast::MemberAccessExpr *expr) {
  Location loc = genLoc(expr->getLoc());
  StringRef name = expr->getMemberName();
  SmallVector<Value> parentExprs = genExpr(expr->getParentExpr());
  ast::Type parentType = expr->getParentExpr()->getType();

  // Handle operation based member access.
  if (ast::OperationType opType = dyn_cast<ast::OperationType>(parentType)) {
    if (isa<ast::AllResultsMemberAccessExpr>(expr)) {
      Type mlirType = genType(expr->getType());
      if (isa<pdl::ValueType>(mlirType))
        return pdl::ResultOp::create(builder, loc, mlirType, parentExprs[0],
                                     builder.getI32IntegerAttr(0));
      return pdl::ResultsOp::create(builder, loc, mlirType, parentExprs[0],
                                    /*index=*/nullptr);
    }

    const ods::Operation *odsOp = opType.getODSOperation();
    if (!odsOp) {
      assert(llvm::isDigit(name[0]) &&
             "unregistered op only allows numeric indexing");
      int32_t resultIndex = 0;
      if (name.getAsInteger(/*Radix=*/10, resultIndex))
        llvm_unreachable("result index should have been validated");
      IntegerAttr index = builder.getI32IntegerAttr(resultIndex);
      return pdl::ResultOp::create(builder, loc, genType(expr->getType()),
                                   parentExprs[0], index);
    }

    // Find the result with the member name or by index.
    ArrayRef<ods::OperandOrResult> results = odsOp->getResults();
    unsigned resultIndex = results.size();
    if (llvm::isDigit(name[0])) {
      name.getAsInteger(/*Radix=*/10, resultIndex);
    } else {
      auto findFn = [&](const ods::OperandOrResult &result) {
        return result.getName() == name;
      };
      resultIndex = llvm::find_if(results, findFn) - results.begin();
    }
    assert(resultIndex < results.size() && "invalid result index");

    // Generate the result access.
    IntegerAttr index = builder.getI32IntegerAttr(resultIndex);
    return pdl::ResultsOp::create(builder, loc, genType(expr->getType()),
                                  parentExprs[0], index);
  }

  // Handle tuple based member access.
  if (auto tupleType = dyn_cast<ast::TupleType>(parentType)) {
    auto elementNames = tupleType.getElementNames();

    // The index is either a numeric index, or a name.
    unsigned index = 0;
    if (llvm::isDigit(name[0]))
      name.getAsInteger(/*Radix=*/10, index);
    else
      index = llvm::find(elementNames, name) - elementNames.begin();

    assert(index < parentExprs.size() && "invalid result index");
    return parentExprs[index];
  }

  llvm_unreachable("unhandled member access expression");
}

Value CodeGen::genExprImpl(const ast::OperationExpr *expr) {
  if (Value opVal = opExprValues.lookup(expr))
    return opVal;

  // Generating the parent block may generate this operation as one of the
  // children of its block.
  Value parentBlock = genParentBlock(expr, expr->getLoc());
  if (Value opVal = opExprValues.lookup(expr))
    return opVal;

  Location loc = genLoc(expr->getLoc());
  std::optional<StringRef> opName = expr->getName();
  opsBeingBuilt.insert(expr);

  // Operands.
  SmallVector<Value> operands;
  for (const ast::Expr *operand : expr->getOperands())
    operands.push_back(genSingleExpr(operand));

  // Attributes.
  SmallVector<StringRef> attrNames;
  SmallVector<Value> attrValues;
  for (const ast::NamedAttributeDecl *attr : expr->getAttributes()) {
    attrNames.push_back(attr->getName().getName());
    attrValues.push_back(genSingleExpr(attr->getValue()));
  }

  // Results.
  SmallVector<Value> results;
  for (const ast::Expr *result : expr->getResultTypes())
    results.push_back(genSingleExpr(result));
  opsBeingBuilt.erase(expr);

  // Within a rewrite, regions are created empty, and the operation is inserted
  // before the operation being replaced, if any.
  bool inRewrite =
      isa<pdl::RewriteOp>(builder.getInsertionBlock()->getParentOp());
  std::optional<unsigned> regionCount;
  Value insertBeforeOp;
  if (inRewrite) {
    if (!expr->getRegions().empty())
      regionCount = expr->getRegions().size();
    if (replaceAnchor) {
      insertBeforeOp = replaceAnchor;
      checkInPlaceOperands(expr, operands);
    }
  }

  Value opVal = pdl::OperationOp::create(
      builder, loc, opName, operands, attrNames, attrValues, results,
      parentBlock, regionCount, insertBeforeOp);
  opExprValues.insert(expr, opVal);
  if (insertBeforeOp)
    inPlaceOps->insert(opVal.getDefiningOp());
  if (!inRewrite)
    genRegions(expr, opVal);
  return opVal;
}

Value CodeGen::genExprImpl(const ast::RangeExpr *expr) {
  SmallVector<Value> elements;
  for (const ast::Expr *element : expr->getElements())
    llvm::append_range(elements, genExpr(element));

  return pdl::RangeOp::create(builder, genLoc(expr->getLoc()),
                              genType(expr->getType()), elements);
}

SmallVector<Value> CodeGen::genExprImpl(const ast::TupleExpr *expr) {
  SmallVector<Value> elements;
  for (const ast::Expr *element : expr->getElements())
    elements.push_back(genSingleExpr(element));
  return elements;
}

Value CodeGen::genExprImpl(const ast::TypeExpr *expr) {
  Type type = parseType(expr->getValue(), builder.getContext());
  assert(type && "invalid MLIR type data");
  return pdl::TypeOp::create(builder, genLoc(expr->getLoc()),
                             builder.getType<pdl::TypeType>(),
                             TypeAttr::get(type));
}

SmallVector<Value>
CodeGen::genConstraintCall(const ast::UserConstraintDecl *decl, Location loc,
                           ValueRange inputs, bool isNegated) {
  // Apply any constraints defined on the arguments to the input values.
  for (auto it : llvm::zip(decl->getInputs(), inputs))
    applyVarConstraints(std::get<0>(it), std::get<1>(it));

  // Generate the constraint call.
  SmallVector<Value> results =
      genConstraintOrRewriteCall<pdl::ApplyNativeConstraintOp>(
          decl, loc, inputs, isNegated);

  // Apply any constraints defined on the results of the constraint.
  for (auto it : llvm::zip(decl->getResults(), results))
    applyVarConstraints(std::get<0>(it), std::get<1>(it));
  return results;
}

SmallVector<Value> CodeGen::genRewriteCall(const ast::UserRewriteDecl *decl,
                                           Location loc, ValueRange inputs) {
  return genConstraintOrRewriteCall<pdl::ApplyNativeRewriteOp>(decl, loc,
                                                               inputs);
}

template <typename PDLOpT, typename T>
SmallVector<Value>
CodeGen::genConstraintOrRewriteCall(const T *decl, Location loc,
                                    ValueRange inputs, bool isNegated) {
  const ast::CompoundStmt *cstBody = decl->getBody();

  // If the decl doesn't have a statement body, it is a native decl.
  if (!cstBody) {
    ast::Type declResultType = decl->getResultType();
    SmallVector<Type> resultTypes;
    if (ast::TupleType tupleType = dyn_cast<ast::TupleType>(declResultType)) {
      for (ast::Type type : tupleType.getElementTypes())
        resultTypes.push_back(genType(type));
    } else {
      resultTypes.push_back(genType(declResultType));
    }
    PDLOpT pdlOp = PDLOpT::create(builder, loc, resultTypes,
                                  decl->getName().getName(), inputs);
    if (isNegated && std::is_same_v<PDLOpT, pdl::ApplyNativeConstraintOp>)
      cast<pdl::ApplyNativeConstraintOp>(pdlOp).setIsNegated(true);
    return pdlOp->getResults();
  }

  // Otherwise, this is a PDLL decl.
  VariableMapTy::ScopeTy varScope(variables);
  OpExprMapTy::ScopeTy opScope(opExprValues);
  BlockExprMapTy::ScopeTy blockScope(blockExprValues);

  // Map the inputs of the call to the decl arguments.
  // Note: This is only valid because we do not support recursion, meaning
  // we don't need to worry about conflicting mappings here.
  for (auto it : llvm::zip(inputs, decl->getInputs()))
    variables.insert(std::get<1>(it), {std::get<0>(it)});

  // Visit the body of the call within the same scope so that any variables,
  // operations, or blocks defined in the body remain visible to the return
  // statement.
  for (const ast::Stmt *childStmt : cstBody->getChildren())
    gen(childStmt);

  // If the decl has no results, there is nothing to do.
  if (cstBody->getChildren().empty())
    return SmallVector<Value>();
  auto *returnStmt = dyn_cast<ast::ReturnStmt>(cstBody->getChildren().back());
  if (!returnStmt)
    return SmallVector<Value>();

  // Otherwise, grab the results from the return statement.
  return genExpr(returnStmt->getResultExpr());
}

//===----------------------------------------------------------------------===//
// MLIRGen
//===----------------------------------------------------------------------===//

OwningOpRef<ModuleOp> mlir::pdll::codegenPDLLToMLIR(
    MLIRContext *mlirContext, const ast::Context &context,
    const llvm::SourceMgr &sourceMgr, const ast::Module &module) {
  CodeGen codegen(mlirContext, context, sourceMgr);
  OwningOpRef<ModuleOp> mlirModule = codegen.generate(module);
  if (!mlirModule || failed(verify(*mlirModule)))
    return nullptr;
  return mlirModule;
}
