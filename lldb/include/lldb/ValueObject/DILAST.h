//===-- DILAST.h ------------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_VALUEOBJECT_DILAST_H
#define LLDB_VALUEOBJECT_DILAST_H

#include "lldb/ValueObject/DILLexer.h"
#include "lldb/ValueObject/ValueObject.h"
#include "llvm/Support/Error.h"
#include <cstdint>
#include <string>

namespace lldb_private::dil {

/// The various types DIL AST nodes (used by the DIL parser).
enum class NodeKind {
  eAlignOfNode,
  eArraySubscriptNode,
  eBinaryOpNode,
  eBitExtractionNode,
  eBooleanLiteralNode,
  eCastNode,
  eConditionalNode,
  eErrorNode,
  eFloatLiteralNode,
  eIdentifierNode,
  eIntegerLiteralNode,
  eMemberOfNode,
  eSizeOfNode,
  eUnaryOpNode,
};

/// The Unary operators recognized by DIL.
enum class UnaryOpKind {
  AddrOf, ///< "&"
  Deref,  ///< "*"
  Minus,  ///< "-"
  Plus,   ///< "+"
  Not,    ///< "~"
  LNot,   ///< "!"
};

/// The binary operators recognized by DIL.
enum class BinaryOpKind {
  Assign,    ///< "="
  Add,       ///< "+"
  Sub,       ///< "-"
  Mul,       ///< "*"
  Div,       ///< "/"
  Rem,       ///< "%"
  And,       ///< "&"
  Xor,       ///< "^"
  Or,        ///< "|"
  Shl,       ///< "<<"
  Shr,       ///< ">>"
  AddAssign, ///< "+="
  SubAssign, ///< "-="
  MulAssign, ///< "*="
  DivAssign, ///< "/="
  RemAssign, ///< "%="
  AndAssign, ///< "&="
  XorAssign, ///< "^="
  OrAssign,  ///< "|="
  ShlAssign, ///< "<<="
  ShrAssign, ///< ">>="
  LAnd,      ///< "&&"
  LOr,       ///< "||"
  LT,        ///< "<"
  GT,        ///< ">"
  LE,        ///< "<="
  GE,        ///< ">="
  EQ,        ///< "=="
  NE,        ///< "!="
};

/// Translates DIL tokens to BinaryOpKind.
BinaryOpKind GetBinaryOpKindFromToken(Token::Kind token_kind);

/// The type casts allowed by DIL.
enum class CastKind {
  eArithmetic,  ///< Casting to a scalar.
  eEnumeration, ///< Casting from a scalar to an enumeration type
  ePointer,     ///< Casting to a pointer type.
  eNone,        ///< Invalid promotion type (results in error).
};

/// Forward declaration, for use in DIL AST nodes. Definition is at the very
/// end of this file.
class Visitor;

/// The rest of the classes in this file, except for the Visitor class at the
/// very end, define all the types of AST nodes used by the DIL parser and
/// expression evaluator. The DIL parser parses the input string and creates
/// the AST parse tree from the AST nodes. The resulting AST node tree gets
/// passed to the DIL expression evaluator, which evaluates the DIL AST nodes
/// and creates/returns a ValueObjectSP containing the result.

/// Base class for AST nodes used by the Data Inspection Language (DIL) parser.
/// All of the specialized types of AST nodes inherit from this (virtual) base
/// class.
class ASTNode {
public:
  ASTNode(uint32_t location, NodeKind kind)
      : m_location(location), m_kind(kind) {}
  virtual ~ASTNode() = default;

  virtual llvm::Expected<lldb::ValueObjectSP> Accept(Visitor *v) const = 0;

  virtual bool IsConstLiteral() const { return false; }

  uint32_t GetLocation() const { return m_location; }
  NodeKind GetKind() const { return m_kind; }

private:
  uint32_t m_location;
  const NodeKind m_kind;
};

using ASTNodeUP = std::unique_ptr<ASTNode>;

class ErrorNode : public ASTNode {
public:
  ErrorNode() : ASTNode(0, NodeKind::eErrorNode) {}
  llvm::Expected<lldb::ValueObjectSP> Accept(Visitor *v) const override;

  static bool classof(const ASTNode &node) {
    return node.GetKind() == NodeKind::eErrorNode;
  }
};

class IdentifierNode : public ASTNode {
public:
  IdentifierNode(uint32_t location, std::string name)
      : ASTNode(location, NodeKind::eIdentifierNode), m_name(std::move(name)) {}

  llvm::Expected<lldb::ValueObjectSP> Accept(Visitor *v) const override;

  std::string GetName() const { return m_name; }

  static bool classof(const ASTNode &node) {
    return node.GetKind() == NodeKind::eIdentifierNode;
  }

private:
  std::string m_name;
};

class MemberOfNode : public ASTNode {
public:
  MemberOfNode(uint32_t location, ASTNodeUP base, bool is_arrow,
               std::string name)
      : ASTNode(location, NodeKind::eMemberOfNode), m_base(std::move(base)),
        m_is_arrow(is_arrow), m_field_name(std::move(name)) {}

  llvm::Expected<lldb::ValueObjectSP> Accept(Visitor *v) const override;

  ASTNode &GetBase() const { return *m_base; }
  bool GetIsArrow() const { return m_is_arrow; }
  llvm::StringRef GetFieldName() const { return llvm::StringRef(m_field_name); }

  static bool classof(const ASTNode &node) {
    return node.GetKind() == NodeKind::eMemberOfNode;
  }

private:
  ASTNodeUP m_base;
  bool m_is_arrow;
  std::string m_field_name;
};

class UnaryOpNode : public ASTNode {
public:
  UnaryOpNode(uint32_t location, UnaryOpKind kind, ASTNodeUP operand)
      : ASTNode(location, NodeKind::eUnaryOpNode), m_kind(kind),
        m_operand(std::move(operand)) {}

  llvm::Expected<lldb::ValueObjectSP> Accept(Visitor *v) const override;

  UnaryOpKind GetKind() const { return m_kind; }
  ASTNode &GetOperand() const { return *m_operand; }

  static bool classof(const ASTNode &node) {
    return node.GetKind() == NodeKind::eUnaryOpNode;
  }

private:
  UnaryOpKind m_kind;
  ASTNodeUP m_operand;
};

class BinaryOpNode : public ASTNode {
public:
  BinaryOpNode(uint32_t location, BinaryOpKind kind, ASTNodeUP lhs,
               ASTNodeUP rhs)
      : ASTNode(location, NodeKind::eBinaryOpNode), m_kind(kind),
        m_lhs(std::move(lhs)), m_rhs(std::move(rhs)) {}

  llvm::Expected<lldb::ValueObjectSP> Accept(Visitor *v) const override;

  BinaryOpKind GetKind() const { return m_kind; }
  ASTNode &GetLHS() const { return *m_lhs; }
  ASTNode &GetRHS() const { return *m_rhs; }

  static bool classof(const ASTNode *node) {
    return node->GetKind() == NodeKind::eBinaryOpNode;
  }

private:
  BinaryOpKind m_kind;
  ASTNodeUP m_lhs;
  ASTNodeUP m_rhs;
};

class ArraySubscriptNode : public ASTNode {
public:
  ArraySubscriptNode(uint32_t location, ASTNodeUP base, ASTNodeUP index)
      : ASTNode(location, NodeKind::eArraySubscriptNode),
        m_base(std::move(base)), m_index(std::move(index)) {}

  llvm::Expected<lldb::ValueObjectSP> Accept(Visitor *v) const override;

  ASTNode &GetBase() const { return *m_base; }
  ASTNode &GetIndex() const { return *m_index; }

  static bool classof(const ASTNode &node) {
    return node.GetKind() == NodeKind::eArraySubscriptNode;
  }

private:
  ASTNodeUP m_base;
  ASTNodeUP m_index;
};

class BitFieldExtractionNode : public ASTNode {
public:
  BitFieldExtractionNode(uint32_t location, ASTNodeUP base,
                         ASTNodeUP first_index, ASTNodeUP last_index)
      : ASTNode(location, NodeKind::eBitExtractionNode),
        m_base(std::move(base)), m_first_index(std::move(first_index)),
        m_last_index(std::move(last_index)) {}

  llvm::Expected<lldb::ValueObjectSP> Accept(Visitor *v) const override;

  ASTNode &GetBase() const { return *m_base; }
  ASTNode &GetFirstIndex() const { return *m_first_index; }
  ASTNode &GetLastIndex() const { return *m_last_index; }

  static bool classof(const ASTNode &node) {
    return node.GetKind() == NodeKind::eBitExtractionNode;
  }

private:
  ASTNodeUP m_base;
  ASTNodeUP m_first_index;
  ASTNodeUP m_last_index;
};

enum class IntegerTypeSuffix { None, Long, LongLong };

class IntegerLiteralNode : public ASTNode {
public:
  IntegerLiteralNode(uint32_t location, llvm::APInt value, uint32_t radix,
                     bool is_unsigned, IntegerTypeSuffix type)
      : ASTNode(location, NodeKind::eIntegerLiteralNode),
        m_value(std::move(value)), m_radix(radix), m_is_unsigned(is_unsigned),
        m_type(type) {}

  llvm::Expected<lldb::ValueObjectSP> Accept(Visitor *v) const override;

  bool IsConstLiteral() const override { return true; }
  const llvm::APInt &GetValue() const { return m_value; }
  uint32_t GetRadix() const { return m_radix; }
  bool IsUnsigned() const { return m_is_unsigned; }
  IntegerTypeSuffix GetTypeSuffix() const { return m_type; }

  static bool classof(const ASTNode &node) {
    return node.GetKind() == NodeKind::eIntegerLiteralNode;
  }

private:
  llvm::APInt m_value;
  uint32_t m_radix;
  bool m_is_unsigned;
  IntegerTypeSuffix m_type;
};

class FloatLiteralNode : public ASTNode {
public:
  FloatLiteralNode(uint32_t location, llvm::APFloat value)
      : ASTNode(location, NodeKind::eFloatLiteralNode),
        m_value(std::move(value)) {}

  llvm::Expected<lldb::ValueObjectSP> Accept(Visitor *v) const override;

  bool IsConstLiteral() const override { return true; }
  const llvm::APFloat &GetValue() const { return m_value; }

  static bool classof(const ASTNode &node) {
    return node.GetKind() == NodeKind::eFloatLiteralNode;
  }

private:
  llvm::APFloat m_value;
};

class BooleanLiteralNode : public ASTNode {
public:
  BooleanLiteralNode(uint32_t location, bool value)
      : ASTNode(location, NodeKind::eBooleanLiteralNode), m_value(value) {}

  llvm::Expected<lldb::ValueObjectSP> Accept(Visitor *v) const override;

  bool IsConstLiteral() const override { return true; }
  bool GetValue() const & { return m_value; }

  static bool classof(const ASTNode &node) {
    return node.GetKind() == NodeKind::eBooleanLiteralNode;
  }

private:
  bool m_value;
};

class CastNode : public ASTNode {
public:
  CastNode(uint32_t location, CompilerType type, ASTNodeUP operand,
           CastKind kind)
      : ASTNode(location, NodeKind::eCastNode), m_type(type),
        m_operand(std::move(operand)), m_cast_kind(kind) {}

  llvm::Expected<lldb::ValueObjectSP> Accept(Visitor *v) const override;

  CompilerType GetType() const { return m_type; }
  ASTNode &GetOperand() const { return *m_operand; }
  CastKind GetCastKind() const { return m_cast_kind; }

  static bool classof(const ASTNode &node) {
    return node.GetKind() == NodeKind::eCastNode;
  }

private:
  CompilerType m_type;
  ASTNodeUP m_operand;
  CastKind m_cast_kind;
};

class ConditionalNode : public ASTNode {
public:
  ConditionalNode(uint32_t location, ASTNodeUP condition, ASTNodeUP true_op,
                  ASTNodeUP false_op)
      : ASTNode(location, NodeKind::eConditionalNode),
        m_condition(std::move(condition)), m_true_op(std::move(true_op)),
        m_false_op(std::move(false_op)) {}

  llvm::Expected<lldb::ValueObjectSP> Accept(Visitor *v) const override;

  ASTNode &GetCondition() const { return *m_condition; }
  ASTNode &GetTrueOperand() const { return *m_true_op; }
  ASTNode &GetFalseOperand() const { return *m_false_op; }

  static bool classof(const ASTNode &node) {
    return node.GetKind() == NodeKind::eConditionalNode;
  }

private:
  ASTNodeUP m_condition;
  ASTNodeUP m_true_op;
  ASTNodeUP m_false_op;
};

class SizeOfNode : public ASTNode {
public:
  SizeOfNode(uint32_t location, ASTNodeUP node)
      : ASTNode(location, NodeKind::eSizeOfNode), m_node_arg(std::move(node)) {}

  SizeOfNode(uint32_t location, CompilerType type)
      : ASTNode(location, NodeKind::eSizeOfNode), m_type_arg(type) {}

  llvm::Expected<lldb::ValueObjectSP> Accept(Visitor *v) const override;

  ASTNode &GetNodeArg() const { return *m_node_arg; }
  CompilerType GetTypeArg() const { return m_type_arg; }

  static bool classof(const ASTNode &node) {
    return node.GetKind() == NodeKind::eSizeOfNode;
  }

private:
  std::string m_name;
  ASTNodeUP m_node_arg;
  CompilerType m_type_arg;
};

class AlignOfNode : public ASTNode {
public:
  AlignOfNode(uint32_t location, CompilerType type)
      : ASTNode(location, NodeKind::eAlignOfNode), m_type_arg(type) {}

  llvm::Expected<lldb::ValueObjectSP> Accept(Visitor *v) const override;

  CompilerType GetTypeArg() const { return m_type_arg; }

  static bool classof(const ASTNode &node) {
    return node.GetKind() == NodeKind::eAlignOfNode;
  }

private:
  CompilerType m_type_arg;
};

/// This class contains one Visit method for each specialized type of
/// DIL AST node. The Visit methods are used to dispatch a DIL AST node to
/// the correct function in the DIL expression evaluator for evaluating that
/// type of AST node.
class Visitor {
public:
  virtual ~Visitor() = default;
  virtual llvm::Expected<lldb::ValueObjectSP>
  Visit(const IdentifierNode &node) = 0;
  virtual llvm::Expected<lldb::ValueObjectSP>
  Visit(const MemberOfNode &node) = 0;
  virtual llvm::Expected<lldb::ValueObjectSP>
  Visit(const UnaryOpNode &node) = 0;
  virtual llvm::Expected<lldb::ValueObjectSP>
  Visit(const BinaryOpNode &node) = 0;
  virtual llvm::Expected<lldb::ValueObjectSP>
  Visit(const ArraySubscriptNode &node) = 0;
  virtual llvm::Expected<lldb::ValueObjectSP>
  Visit(const BitFieldExtractionNode &node) = 0;
  virtual llvm::Expected<lldb::ValueObjectSP>
  Visit(const IntegerLiteralNode &node) = 0;
  virtual llvm::Expected<lldb::ValueObjectSP>
  Visit(const FloatLiteralNode &node) = 0;
  virtual llvm::Expected<lldb::ValueObjectSP>
  Visit(const BooleanLiteralNode &node) = 0;
  virtual llvm::Expected<lldb::ValueObjectSP> Visit(const CastNode &node) = 0;
  virtual llvm::Expected<lldb::ValueObjectSP>
  Visit(const ConditionalNode &node) = 0;
  virtual llvm::Expected<lldb::ValueObjectSP> Visit(const SizeOfNode &node) = 0;
  virtual llvm::Expected<lldb::ValueObjectSP>
  Visit(const AlignOfNode &node) = 0;
};

} // namespace lldb_private::dil

#endif // LLDB_VALUEOBJECT_DILAST_H
