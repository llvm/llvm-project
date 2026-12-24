//===-- lib/Parser/openmp-parsers.cpp -------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Top-level grammar specification for OpenMP.
// See OpenMP-4.5-grammar.txt for documentation.

#include "basic-parsers.h"
#include "expr-parsers.h"
#include "misc-parsers.h"
#include "stmt-parser.h"
#include "token-parsers.h"
#include "type-parser-implementation.h"
#include "flang/Parser/openmp-utils.h"
#include "flang/Parser/parse-tree.h"
#include "flang/Parser/tools.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/Bitset.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Frontend/OpenMP/OMP.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cctype>
#include <iterator>
#include <list>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

// OpenMP Directives and Clauses
namespace Fortran::parser {
using namespace Fortran::parser::omp;

// Helper function to print the buffer contents starting at the current point.
[[maybe_unused]] static std::string ahead(const ParseState &state) {
  return std::string(
      state.GetLocation(), std::min<size_t>(64, state.BytesRemaining()));
}

// Accept the standard "!$omp" sentinel as well as the implementation-defined
// extension sentinels "!$omx" (fixed form) and "!$ompx" (free form) defined in
// OpenMP 5.2, section 3.1.  The prescanner normalizes the comment character of
// fixed-form sentinels (c$omx, *$omx) to '!'.
//
// The extension sentinels are tried before "!$omp".  Because "omp" is a prefix
// of "ompx", matching "!$omp" first would consume the start of an "!$ompx" line
// and leave a stray "x" ahead of the directive name; trying "!$ompx"/"!$omx"
// first avoids that.  "_sptok" (rather than "_id") is required because in fixed
// form the prescanner can emit the sentinel immediately followed by the
// directive name with no intervening space (e.g. "c$omp0parallel" becomes
// "!$ompparallel"); "_id" would reject such a token because it is followed by
// an identifier character.
constexpr auto ompxSentinel = "!$OMPX "_sptok || "!$OMX "_sptok;
constexpr auto ompSentinel = "!$OMP "_sptok;
constexpr auto startOmpLine =
    skipStuffBeforeStatement >> (ompxSentinel || ompSentinel);
constexpr auto endOmpLine = space >> endOfLine;

constexpr auto logicalConstantExpr{logical(constantExpr)};
constexpr auto scalarLogicalConstantExpr{scalar(logicalConstantExpr)};

// Prevent accidental use of Parser<OmpClauseList>. Use OmpClauseListParser
// instead.
template <>
auto Parser<OmpClauseList>::Parse(ParseState &state)
    -> std::optional<OmpClauseList> = delete;

// Prevent accidental use of Parser<OmpDirectiveSpecification>.
// Use OmpDirectiveSpecificationParser instead.
template <>
auto Parser<OmpDirectiveSpecification>::Parse(ParseState &)
    -> std::optional<OmpDirectiveSpecification> = delete;

// Parser that wraps the result of another parser into a Block. If the given
// parser succeeds, the result is a block containing the ExecutionPartConstruct
// result of the argument parser. Otherwise the parser fails.
template <typename ExecParser> struct AsBlockParser {
  using resultType = Block;
  static_assert(
      std::is_same_v<typename ExecParser::resultType, ExecutionPartConstruct>);

  constexpr AsBlockParser(ExecParser epc) : epc_(epc) {}
  std::optional<resultType> Parse(ParseState &state) const {
    if (auto &&exec{attempt(epc_).Parse(state)}) {
      Block body;
      body.push_back(std::move(*exec));
      return std::move(body); // std::move for GCC 7.5.0
    }
    return std::nullopt;
  }

private:
  const ExecParser epc_;
};

template <typename ExecParser,
    typename = std::enable_if<std::is_same_v<typename ExecParser::resultType,
        ExecutionPartConstruct>>>
constexpr auto asBlock(ExecParser epc) {
  return AsBlockParser<ExecParser>(epc);
}

// Given a parser for a single element, and a parser for a list of elements
// of the same type, create a parser that constructs the entire list by having
// the single element be the head of the list, and the rest be the tail.
template <typename ParserH, typename ParserT> struct ConsParser {
  static_assert(std::is_same_v<std::list<typename ParserH::resultType>,
      typename ParserT::resultType>);

  using resultType = typename ParserT::resultType;
  constexpr ConsParser(ParserH h, ParserT t) : head_(h), tail_(t) {}

  std::optional<resultType> Parse(ParseState &state) const {
    if (auto &&first{head_.Parse(state)}) {
      if (auto rest{tail_.Parse(state)}) {
        rest->push_front(std::move(*first));
        return std::move(*rest);
      }
    }
    return std::nullopt;
  }

private:
  const ParserH head_;
  const ParserT tail_;
};

template <typename ParserH, typename ParserT,
    typename ValueH = typename ParserH::resultType,
    typename ValueT = typename ParserT::resultType,
    typename = std::enable_if_t<std::is_same_v<std::list<ValueH>, ValueT>>>
constexpr auto cons(ParserH head, ParserT tail) {
  return ConsParser<ParserH, ParserT>(head, tail);
}

// Given a parser P for a wrapper class, invoke P, and if it succeeds return
// the wrapped object.
template <typename Parser> struct UnwrapParser {
  static_assert(
      Parser::resultType::WrapperTrait::value && "Wrapper class required");
  using resultType = decltype(Parser::resultType::v);
  constexpr UnwrapParser(Parser p) : parser_(p) {}

  std::optional<resultType> Parse(ParseState &state) const {
    if (auto result{parser_.Parse(state)}) {
      return result->v;
    }
    return std::nullopt;
  }

private:
  const Parser parser_;
};

template <typename Parser> constexpr auto unwrap(const Parser &p) {
  return UnwrapParser<Parser>(p);
}

// Check (without advancing the parsing location) if the next thing in the
// input would be accepted by the "checked" parser, and if so, run the "parser"
// parser.
// The intended use is with the "checker" parser being some token, followed
// by a more complex parser that consumes the token plus more things, e.g.
// "PARALLEL"_id >= OmpDirectiveSpecificationParser{}.
//
// The >= has a higher precedence than ||, so it can be used just like >>
// in an alternatives parser without parentheses.
template <typename PA, typename PB>
constexpr auto operator>=(PA checker, PB parser) {
  return lookAhead(checker) >> parser;
}

// This parser succeeds if the given parser succeeds, and the result
// satisfies the given condition. Specifically, it succeeds if:
// 1. The parser given as the argument succeeds, and
// 2. The condition function (called with PA::resultType) returns true
//    for the result.
template <typename PA, typename CF> struct PredicatedParser {
  using resultType = typename PA::resultType;

  constexpr PredicatedParser(PA parser, CF condition)
      : parser_(parser), condition_(condition) {}

  std::optional<resultType> Parse(ParseState &state) const {
    if (auto result{parser_.Parse(state)}; result && condition_(*result)) {
      return result;
    }
    return std::nullopt;
  }

private:
  const PA parser_;
  const CF condition_;
};

template <typename PA, typename CF>
constexpr auto predicated(PA parser, CF condition) {
  return PredicatedParser(parser, condition);
}

/// Parse OpenMP directive name (this includes compound directives).
struct OmpDirectiveNameParser {
  using resultType = OmpDirectiveName;
  using Token = TokenStringMatch<false, false>;

  std::optional<resultType> Parse(ParseState &state) const {
    if (state.BytesRemaining() == 0) {
      return std::nullopt;
    }
    auto begin{state.GetLocation()};
    char next{static_cast<char>(std::tolower(*begin))};

    for (const NameWithId &nid : directives_starting_with(next)) {
      if (attempt(Token(nid.first.data())).Parse(state)) {
        OmpDirectiveName n;
        // We can't tell which one "ordered" corresponds to here,
        // so normalize it to OMPD_ordered_standalone.
        if (nid.second == llvm::omp::Directive::OMPD_ordered_blockassoc) {
          n.v = llvm::omp::Directive::OMPD_ordered_standalone;
        } else {
          n.v = nid.second;
        }
        n.source = parser::CharBlock(begin, state.GetLocation());
        return n;
      }
    }
    return std::nullopt;
  }

private:
  using NameWithId = std::pair<std::string, llvm::omp::Directive>;
  using ConstIterator = std::vector<NameWithId>::const_iterator;

  llvm::iterator_range<ConstIterator> directives_starting_with(
      char initial) const;
  void initTokens(std::vector<NameWithId>[]) const;
};

llvm::iterator_range<OmpDirectiveNameParser::ConstIterator>
OmpDirectiveNameParser::directives_starting_with(char initial) const {
  static const std::vector<NameWithId> empty{};
  if (initial < 'a' || initial > 'z') {
    return llvm::make_range(std::cbegin(empty), std::cend(empty));
  }

  static std::vector<NameWithId> table['z' - 'a' + 1];
  [[maybe_unused]] static bool init = (initTokens(table), true);

  int index = initial - 'a';
  return llvm::make_range(std::cbegin(table[index]), std::cend(table[index]));
}

void OmpDirectiveNameParser::initTokens(std::vector<NameWithId> table[]) const {
  for (size_t i{0}, e{llvm::omp::Directive_enumSize}; i != e; ++i) {
    llvm::StringSet spellings;
    auto id{static_cast<llvm::omp::Directive>(i)};
    for (llvm::omp::Version version : llvm::omp::getOpenMPVersions()) {
      spellings.insert(llvm::omp::getOpenMPDirectiveName(id, version));
    }
    for (auto &[name, _] : spellings) {
      char initial{static_cast<char>(std::tolower(name.front()))};
      table[initial - 'a'].emplace_back(name.str(), id);
    }
  }
  // Sort the table with respect to the directive name length in a descending
  // order. This is to make sure that longer names are tried first, before
  // any potential prefix (e.g. "target update" before "target").
  for (int initial{'a'}; initial != 'z' + 1; ++initial) {
    llvm::stable_sort(table[initial - 'a'],
        [](auto &a, auto &b) { return a.first.size() > b.first.size(); });
  }
}

// --- Common types ---------------------------------------------------

TYPE_PARSER(construct<common::OmpDependenceKind>(
    "DEPOBJ" >> pure(common::OmpDependenceKind::Depobj) ||
    "IN"_id >> pure(common::OmpDependenceKind::In) ||
    "INOUT"_id >> pure(common::OmpDependenceKind::Inout) ||
    "INOUTSET" >> pure(common::OmpDependenceKind::Inoutset) ||
    "MUTEXINOUTSET" >> pure(common::OmpDependenceKind::Mutexinoutset) ||
    "OUT" >> pure(common::OmpDependenceKind::Out)))

TYPE_PARSER(construct<common::OmpMemoryOrderType>(
    "ACQ_REL" >> pure(common::OmpMemoryOrderType::Acq_Rel) ||
    "ACQUIRE" >> pure(common::OmpMemoryOrderType::Acquire) ||
    "RELAXED" >> pure(common::OmpMemoryOrderType::Relaxed) ||
    "RELEASE" >> pure(common::OmpMemoryOrderType::Release) ||
    "SEQ_CST" >> pure(common::OmpMemoryOrderType::Seq_Cst)))

static bool IsReservedName(const Name &name) {
  llvm::StringRef s(name.source.begin(), name.source.size());
  return s.starts_with_insensitive("OMP_") ||
      s.starts_with_insensitive("OMPX_");
}

TYPE_PARSER( //
    construct<OmpReservedIdentifier>(predicated(name, IsReservedName)))

struct LocatorParser {
  using resultType = OmpLocator;
  using Token = TokenStringMatch<false, false>;

  std::optional<resultType> Parse(ParseState &state) const {
    // Parse x(...)(...) as a substring instead of a function reference.
    auto funcRef{functionReference / !lookAhead("("_tok)};
    if (auto &&result{attempt(funcRef).Parse(state)}) {
      return std::move(*result);
    }
    for (llvm::StringRef n : llvm::omp::getReservedLocatorNames()) {
      auto match{Token(n.data(), n.size())};
      if (auto &&result{attempt(match >= name).Parse(state)}) {
        return OmpReservedIdentifier(std::move(*result));
      }
    }
    return std::nullopt;
  }
};

TYPE_PARSER(construct<OmpLocator>(LocatorParser{}))

TYPE_PARSER( //
    construct<OmpObject>(Parser<OmpLocator>{}) ||
    construct<OmpObject>(designator) ||
    "/" >> construct<OmpObject>(name) / "/" ||
    construct<OmpObject>(sourced(construct<OmpObject::Invalid>(
        "//"_tok >> pure(OmpObject::Invalid::Kind::BlankCommonBlock)))))

// --- Modifier helpers -----------------------------------------------

template <typename Clause, typename Separator> struct ModifierList {
  constexpr ModifierList(Separator sep) : sep_(sep) {}
  constexpr ModifierList(const ModifierList &) = default;
  constexpr ModifierList(ModifierList &&) = default;

  using resultType = std::list<typename Clause::Modifier>;

  std::optional<resultType> Parse(ParseState &state) const {
    auto listp{nonemptySeparated(Parser<typename Clause::Modifier>{}, sep_)};
    if (auto result{attempt(listp).Parse(state)}) {
      if (!attempt(":"_tok).Parse(state)) {
        return std::nullopt;
      }
      return std::move(result);
    }
    return resultType{};
  }

private:
  const Separator sep_;
};

// Use a function to create ModifierList because functions allow "partial"
// template argument deduction: "modifierList<Clause>(sep)" would be legal,
// while "ModifierList<Clause>(sep)" would complain about a missing template
// argument "Separator".
template <typename Clause, typename Separator>
constexpr ModifierList<Clause, Separator> modifierList(Separator sep) {
  return ModifierList<Clause, Separator>(sep);
}

// Parse the input as any modifier from ClauseTy, but only succeed if
// the result was the SpecificTy. It requires that SpecificTy is one
// of the alternatives in ClauseTy::Modifier.
// The reason to have this is that ClauseTy::Modifier has "source",
// while specific modifiers don't. This class allows to parse a specific
// modifier together with obtaining its location.
template <typename SpecificTy, typename ClauseTy>
struct SpecificModifierParser {
  using resultType = typename ClauseTy::Modifier;
  std::optional<resultType> Parse(ParseState &state) const {
    if (auto result{attempt(Parser<resultType>{}).Parse(state)}) {
      if (std::holds_alternative<SpecificTy>(result->u)) {
        return result;
      }
    }
    return std::nullopt;
  }
};

// --- Iterator helpers -----------------------------------------------

static EntityDecl MakeEntityDecl(ObjectName &&name) {
  return EntityDecl(
      /*ObjectName=*/std::move(name), std::optional<ArraySpec>{},
      std::optional<CoarraySpec>{}, std::optional<CharLength>{},
      std::optional<Initialization>{});
}

// [5.0:47:17-18] In an iterator-specifier, if the iterator-type is not
// specified then the type of that iterator is default integer.
// [5.0:49:14] The iterator-type must be an integer type.
static std::list<EntityDecl> makeEntityList(std::list<ObjectName> &&names) {
  std::list<EntityDecl> entities;

  for (auto iter = names.begin(), end = names.end(); iter != end; ++iter) {
    entities.push_back(MakeEntityDecl(std::move(*iter)));
  }
  return entities;
}

static TypeDeclarationStmt makeIterSpecDecl(
    DeclarationTypeSpec &&spec, std::list<ObjectName> &&names) {
  return TypeDeclarationStmt(
      std::move(spec), std::list<AttrSpec>{}, makeEntityList(std::move(names)));
}

static TypeDeclarationStmt makeIterSpecDecl(std::list<ObjectName> &&names) {
  // Assume INTEGER without kind selector.
  DeclarationTypeSpec typeSpec(
      IntrinsicTypeSpec{IntegerTypeSpec{std::nullopt}});

  return TypeDeclarationStmt(std::move(typeSpec), std::list<AttrSpec>{},
      makeEntityList(std::move(names)));
}

// --- Stylized expression handling -----------------------------------

// OpenMP has a concept of am "OpenMP stylized expression". Syntactially
// it looks like a typical Fortran expression (or statement), except:
// - the only variables allowed in it are OpenMP special variables, the
//   exact set of these variables depends on the specific case of the
//   stylized expression
// - the special OpenMP variables present may assume one or more types,
//   and the expression should be semantically valid for each type.
//
// The stylized expression can be thought of as a template, which will be
// instantiated for each type provided somewhere in the context in which
// the stylized expression appears.
//
// AST nodes:
// - OmpStylizedExpression: contains the source string for the expression,
//   plus the list of instances (OmpStylizedInstance).
// - OmpStylizedInstance: corresponds to the instantiation of the stylized
//   expression for a specific type. The way that the type is specified is
//   by creating declarations (OmpStylizedDeclaration) for the special
//   variables. Together with the AST tree corresponding to the stylized
//   expression the instantiation has enough information for semantic
//   analysis. Each instance has its own scope, and the special variables
//   have their own Symbol's (local to the scope).
// - OmpStylizedDeclaration: encapsulates the information that the visitors
//   in resolve-names can use to "emulate" a declaration for a special
//   variable and allow name resolution in the instantiation AST to work.
//
// Implementation specifics:
// The semantic analysis stores "evaluate::Expr" in each AST node rooted
// in parser::Expr (in the typedExpr member). The evaluate::Expr is specific
// to a given type, and so to allow different types for a given expression,
// for each type a separate copy of the parser::Expr subtree is created.
// Normally, AST nodes are non-copyable (copy-ctor is deleted), so to create
// several copies of a subtree, the same source string is parsed several
// times. The ParseState member in OmpStylizedExpression is the parser state
// immediately before the stylized expression.
//
// Initially, when OmpStylizedExpression is first created, the expression is
// parsed as if it was an actual code, but this parsing is only done to
// establish where the stylized expression ends (in the source). The source
// and the initial parser state are stored in the object, and the instance
// list is empty.
// Once the parsing of the containing OmpDirectiveSpecification completes,
// a post-processing "parser" (OmpStylizedInstanceCreator) executes. This
// post-processor examines the directive specification to see if it expects
// any stylized expressions to be contained in it, and then instantiates
// them for each such directive.

template <typename A> struct NeverParser {
  using resultType = A;
  std::optional<resultType> Parse(ParseState &state) const {
    // Always fail, but without any messages.
    return std::nullopt;
  }
};

template <typename A> constexpr auto never() { return NeverParser<A>{}; }

// Parser for optional<T> which always succeeds and returns std::nullptr.
// It's only needed to produce "std::optional<CallStmt::Chevrons>" in
// CallStmt.
template <typename A, typename B = void> struct NullParser;
template <typename B> struct NullParser<std::optional<B>> {
  using resultType = std::optional<B>;
  std::optional<resultType> Parse(ParseState &) const {
    return resultType{std::nullopt};
  }
};

template <typename A> constexpr auto null() { return NullParser<A>{}; }

// OmpStylizedDeclaration and OmpStylizedInstance are helper classes, and
// don't correspond to anything in the source. Their parsers should still
// exist, but they should never be executed.
TYPE_PARSER(construct<OmpStylizedDeclaration>(never<OmpStylizedDeclaration>()))
TYPE_PARSER(construct<OmpStylizedInstance>(never<OmpStylizedInstance>()))

TYPE_PARSER( //
    construct<OmpStylizedInstance::Instance>(Parser<AssignmentStmt>{}) ||
    construct<OmpStylizedInstance::Instance>(
        sourced(construct<CallStmt>(Parser<ProcedureDesignator>{},
            null<std::optional<CallStmt::Chevrons>>(),
            parenthesized(optionalList(actualArgSpec))))) ||
    construct<OmpStylizedInstance::Instance>(indirect(expr)))

struct OmpStylizedExpressionParser {
  using resultType = OmpStylizedExpression;

  std::optional<resultType> Parse(ParseState &state) const {
    auto *saved{new ParseState(state)};
    auto getSource{verbatim(Parser<OmpStylizedInstance::Instance>{} >> ok)};
    if (auto &&ok{getSource.Parse(state)}) {
      OmpStylizedExpression result{std::list<OmpStylizedInstance>{}};
      result.source = ok->source;
      result.state = saved;
      // result.v remains empty
      return std::move(result);
    }
    delete saved;
    return std::nullopt;
  }
};

static void Instantiate(OmpStylizedExpression &ose,
    llvm::ArrayRef<const OmpTypeName *> types, llvm::ArrayRef<CharBlock> vars) {
  // 1. For each var in the vars list, declare it with the corresponding
  //    type from types.
  // 2. Run the parser to get the AST for the stylized expression.
  // 3. Create OmpStylizedInstance and append it to the list in ose.
  assert(types.size() == vars.size() && "List size mismatch");
  // A ParseState object is irreversibly modified during parsing (in
  // particular, it cannot be rewound to an earlier position in the source).
  // Because of that we need to create a local copy for each instantiation.
  // If rewinding was possible, we could just use the current one, and we
  // wouldn't need to save it in the AST node.
  ParseState state{DEREF(ose.state)};

  std::list<OmpStylizedDeclaration> decls;
  for (auto [type, var] : llvm::zip_equal(types, vars)) {
    decls.emplace_back(OmpStylizedDeclaration{
        common::Reference(*type), MakeEntityDecl(Name{var})});
  }

  if (auto &&instance{Parser<OmpStylizedInstance::Instance>{}.Parse(state)}) {
    ose.v.emplace_back(
        OmpStylizedInstance{std::move(decls), std::move(*instance)});
  }
}

static void InstantiateForTypes(OmpStylizedExpression &ose,
    const OmpTypeNameList &typeNames, llvm::ArrayRef<CharBlock> vars) {
  // For each type in the type list, declare all variables in vars with
  // that type, and complete the instantiation.
  for (const OmpTypeName &t : typeNames.v) {
    std::vector<const OmpTypeName *> types(vars.size(), &t);
    Instantiate(ose, types, vars);
  }
}

static void InstantiateDeclareReduction(OmpDirectiveSpecification &spec) {
  // There can be arguments/clauses that don't make sense, that analysis
  // is left until semantic checks. Tolerate any unexpected stuff.
  auto *rspec{GetFirstArgument<OmpReductionSpecifier>(spec)};
  if (!rspec) {
    return;
  }

  const OmpTypeNameList &typeNames{std::get<OmpTypeNameList>(rspec->t)};

  if (auto *cexpr{
          const_cast<OmpCombinerExpression *>(GetCombinerExpr(*rspec))}) {
    InstantiateForTypes(*cexpr, typeNames, OmpCombinerExpression::Variables());
    delete cexpr->state;
    cexpr->state = nullptr;
  }

  for (const OmpClause &clause : spec.Clauses().v) {
    llvm::omp::Clause id{clause.Id()};
    if (id == llvm::omp::Clause::OMPC_combiner) {
      if (auto *cexpr{
              const_cast<OmpCombinerExpression *>(GetCombinerExpr(clause))}) {
        InstantiateForTypes(
            *cexpr, typeNames, OmpCombinerExpression::Variables());
        delete cexpr->state;
        cexpr->state = nullptr;
      }
    } else if (id == llvm::omp::Clause::OMPC_initializer) {
      if (auto *iexpr{const_cast<OmpInitializerExpression *>(
              GetInitializerExpr(clause))}) {
        InstantiateForTypes(
            *iexpr, typeNames, OmpInitializerExpression::Variables());
        delete iexpr->state;
        iexpr->state = nullptr;
      }
    }
  }
}

static void InstantiateStylizedDirective(OmpDirectiveSpecification &spec) {
  const OmpDirectiveName &dirName{spec.DirName()};
  if (dirName.v == llvm::omp::Directive::OMPD_declare_reduction) {
    InstantiateDeclareReduction(spec);
  }
}

template <typename P,
    typename = std::enable_if_t<
        std::is_same_v<typename P::resultType, OmpDirectiveSpecification>>>
struct OmpStylizedInstanceCreator {
  using resultType = OmpDirectiveSpecification;
  constexpr OmpStylizedInstanceCreator(P p) : parser_(p) {}

  std::optional<resultType> Parse(ParseState &state) const {
    if (auto &&spec{parser_.Parse(state)}) {
      InstantiateStylizedDirective(*spec);
      return std::move(spec);
    }
    return std::nullopt;
  }

private:
  const P parser_;
};

template <typename P>
OmpStylizedInstanceCreator(P) -> OmpStylizedInstanceCreator<P>;

// --- Parsers for types ----------------------------------------------

TYPE_PARSER( //
    sourced(construct<OmpTypeName>(Parser<DeclarationTypeSpec>{})) ||
    sourced(construct<OmpTypeName>(Parser<TypeSpec>{})))

// --- Parsers for arguments ------------------------------------------

// At the moment these are only directive arguments. This is needed for
// parsing directive-specification.

TYPE_PARSER(construct<OmpBaseVariantNames>(
    Parser<OmpObject>{} / ":", Parser<OmpObject>{}))

// Make the parsing of OmpArgument directive-sensitive. The issue is that
// name1:name2 can match either OmpBaseVariantNames or OmpReductionSpecifier.
// In the former case, "name2" is a name of a function, in the latter, of a
// type. To resolve the conflict we need information provided by name
// resolution, but by that time we can't modify the AST anymore, and the
// name resolution may have implicitly declared a symbol, or issued a message.
template <llvm::omp::Directive Id = llvm::omp::Directive::OMPD_unknown>
struct OmpArgumentParser {
  using resultType = OmpArgument;

  std::optional<resultType> Parse(ParseState &state) const {
    constexpr auto parser{sourced(first( //
        construct<OmpArgument>(Parser<OmpMapperSpecifier>{}),
        // By default, prefer OmpReductionSpecifier over OmpBaseVariantNames.
        construct<OmpArgument>(Parser<OmpReductionSpecifier>{}),
        construct<OmpArgument>(Parser<OmpObject>{})))};
    return parser.Parse(state);
  }
};

template <>
struct OmpArgumentParser<llvm::omp::Directive::OMPD_declare_variant> {
  using resultType = OmpArgument;

  std::optional<resultType> Parse(ParseState &state) const {
    constexpr auto parser{sourced(first( //
        construct<OmpArgument>(Parser<OmpMapperSpecifier>{}),
        // In DECLARE_VARIANT parse OmpBaseVariantNames instead of
        // OmpReductionSpecifier.
        construct<OmpArgument>(Parser<OmpBaseVariantNames>{}),
        construct<OmpArgument>(Parser<OmpObject>{})))};
    return parser.Parse(state);
  }
};

template <llvm::omp::Directive Id = llvm::omp::Directive::OMPD_unknown>
struct OmpArgumentListParser {
  using resultType = OmpArgumentList;

  std::optional<resultType> Parse(ParseState &state) const {
    return sourced(
        construct<OmpArgumentList>(nonemptyList(OmpArgumentParser<Id>{})))
        .Parse(state);
  }
};

// 2.15.3.6 REDUCTION (reduction-identifier: variable-name-list)
TYPE_PARSER(construct<OmpReductionIdentifier>(Parser<DefinedOperator>{}) ||
    construct<OmpReductionIdentifier>(Parser<ProcedureDesignator>{}))

TYPE_PARSER(construct<OmpReductionSpecifier>( //
    Parser<OmpReductionIdentifier>{},
    ":"_tok >> nonemptyList(Parser<OmpTypeName>{}),
    maybe(":"_tok >> Parser<OmpCombinerExpression>{})))

// --- Parsers for context traits -------------------------------------

static std::string nameToString(Name &&name) { return name.ToString(); }

TYPE_PARSER(sourced(construct<OmpTraitPropertyName>( //
    construct<OmpTraitPropertyName>(space >> charLiteralConstantWithoutKind) ||
    construct<OmpTraitPropertyName>(
        applyFunction(nameToString, Parser<Name>{})))))

TYPE_PARSER(sourced(construct<OmpTraitScore>( //
    "SCORE"_id >> parenthesized(scalarIntExpr))))

TYPE_PARSER(sourced(construct<OmpTraitPropertyExtension::Complex>(
    Parser<OmpTraitPropertyName>{},
    parenthesized(nonemptySeparated(
        indirect(Parser<OmpTraitPropertyExtension>{}), ",")))))

TYPE_PARSER(sourced(construct<OmpTraitPropertyExtension>(
    construct<OmpTraitPropertyExtension>(
        Parser<OmpTraitPropertyExtension::Complex>{}) ||
    construct<OmpTraitPropertyExtension>(Parser<OmpTraitPropertyName>{}) ||
    construct<OmpTraitPropertyExtension>(scalarExpr))))

TYPE_PARSER(construct<OmpTraitSelectorName::Value>(
    "ARCH"_id >> pure(OmpTraitSelectorName::Value::Arch) ||
    "ATOMIC_DEFAULT_MEM_ORDER"_id >>
        pure(OmpTraitSelectorName::Value::Atomic_Default_Mem_Order) ||
    "CONDITION"_id >> pure(OmpTraitSelectorName::Value::Condition) ||
    "DEVICE_NUM"_id >> pure(OmpTraitSelectorName::Value::Device_Num) ||
    "EXTENSION"_id >> pure(OmpTraitSelectorName::Value::Extension) ||
    "ISA"_id >> pure(OmpTraitSelectorName::Value::Isa) ||
    "KIND"_id >> pure(OmpTraitSelectorName::Value::Kind) ||
    "REQUIRES"_id >> pure(OmpTraitSelectorName::Value::Requires) ||
    "SIMD"_id >> pure(OmpTraitSelectorName::Value::Simd) ||
    "UID"_id >> pure(OmpTraitSelectorName::Value::Uid) ||
    "VENDOR"_id >> pure(OmpTraitSelectorName::Value::Vendor)))

TYPE_PARSER(sourced(construct<OmpTraitSelectorName>(
    // Parse predefined names first (because of SIMD).
    construct<OmpTraitSelectorName>(Parser<OmpTraitSelectorName::Value>{}) ||
    construct<OmpTraitSelectorName>(unwrap(OmpDirectiveNameParser{})) ||
    // identifier-or-string for extensions
    construct<OmpTraitSelectorName>(
        applyFunction(nameToString, Parser<Name>{})) ||
    construct<OmpTraitSelectorName>(space >> charLiteralConstantWithoutKind))))

// Parser for OmpTraitSelector::Properties
template <typename... PropParser>
static constexpr auto propertyListParser(PropParser... pp) {
  // Parse the property list "(score(expr): item1...)" in three steps:
  // 1. Parse the "("
  // 2. Parse the optional "score(expr):"
  // 3. Parse the "item1, ...)", together with the ")".
  // The reason for including the ")" in the 3rd step is to force parsing
  // the entire list in each of the alternative property parsers. Otherwise,
  // the name parser could stop after "foo" in "(foo, bar(1))", without
  // allowing the next parser to give the list a try.
  using P = OmpTraitProperty;
  return maybe("(" >> //
      construct<OmpTraitSelector::Properties>(
          maybe(Parser<OmpTraitScore>{} / ":"),
          (attempt(nonemptyList(sourced(construct<P>(pp))) / ")") || ...)));
}

// Parser for OmpTraitSelector
struct TraitSelectorParser {
  using resultType = OmpTraitSelector;

  constexpr TraitSelectorParser(Parser<OmpTraitSelectorName> p) : np(p) {}

  std::optional<resultType> Parse(ParseState &state) const {
    auto name{attempt(np).Parse(state)};
    if (!name.has_value()) {
      return std::nullopt;
    }

    // Default fallback parser for lists that cannot be parser using the
    // primary property parser.
    auto extParser{Parser<OmpTraitPropertyExtension>{}};

    if (auto *v{std::get_if<OmpTraitSelectorName::Value>(&name->u)}) {
      // (*) The comments below show the sections of the OpenMP spec that
      // describe given trait. The cases marked with a (*) are those where
      // the spec doesn't assign any list-type to these traits, but for
      // convenience they can be treated as if they were.
      switch (*v) {
      // name-list properties
      case OmpTraitSelectorName::Value::Arch: // [6.0:319:18]
      case OmpTraitSelectorName::Value::Extension: // [6.0:319:30]
      case OmpTraitSelectorName::Value::Isa: // [6.0:319:15]
      case OmpTraitSelectorName::Value::Kind: // [6.0:319:10]
      case OmpTraitSelectorName::Value::Uid: // [6.0:319:23](*)
      case OmpTraitSelectorName::Value::Vendor: { // [6.0:319:27]
        auto pp{propertyListParser(Parser<OmpTraitPropertyName>{}, extParser)};
        return OmpTraitSelector(std::move(*name), std::move(*pp.Parse(state)));
      }
      // clause-list
      case OmpTraitSelectorName::Value::Atomic_Default_Mem_Order:
        // [6.0:321:26-29](*)
      case OmpTraitSelectorName::Value::Requires: // [6.0:319:33]
      case OmpTraitSelectorName::Value::Simd: { // [6.0:318:31]
        auto pp{propertyListParser(indirect(Parser<OmpClause>{}), extParser)};
        return OmpTraitSelector(std::move(*name), std::move(*pp.Parse(state)));
      }
      // expr-list
      case OmpTraitSelectorName::Value::Condition: // [6.0:321:33](*)
      case OmpTraitSelectorName::Value::Device_Num: { // [6.0:321:23-24](*)
        auto pp{propertyListParser(scalarExpr, extParser)};
        return OmpTraitSelector(std::move(*name), std::move(*pp.Parse(state)));
      }
      } // switch
    } else {
      // The other alternatives are `llvm::omp::Directive`, and `std::string`.
      // The former doesn't take any properties[1], the latter is a name of an
      // extension[2].
      // [1] [6.0:319:1-2]
      // [2] [6.0:319:36-37]
      auto pp{propertyListParser(extParser)};
      return OmpTraitSelector(std::move(*name), std::move(*pp.Parse(state)));
    }

    llvm_unreachable("Unhandled trait name?");
  }

private:
  const Parser<OmpTraitSelectorName> np;
};

TYPE_PARSER(sourced(construct<OmpTraitSelector>(
    sourced(TraitSelectorParser(Parser<OmpTraitSelectorName>{})))))

TYPE_PARSER(construct<OmpTraitSetSelectorName::Value>(
    "CONSTRUCT"_id >> pure(OmpTraitSetSelectorName::Value::Construct) ||
    "DEVICE"_id >> pure(OmpTraitSetSelectorName::Value::Device) ||
    "IMPLEMENTATION"_id >>
        pure(OmpTraitSetSelectorName::Value::Implementation) ||
    "TARGET_DEVICE"_id >> pure(OmpTraitSetSelectorName::Value::Target_Device) ||
    "USER"_id >> pure(OmpTraitSetSelectorName::Value::User)))

TYPE_PARSER(sourced(construct<OmpTraitSetSelectorName>(
    Parser<OmpTraitSetSelectorName::Value>{})))

TYPE_PARSER(sourced(construct<OmpTraitSetSelector>( //
    Parser<OmpTraitSetSelectorName>{},
    "=" >> braced(nonemptySeparated(Parser<OmpTraitSelector>{}, ",")))))

TYPE_PARSER(sourced(construct<OmpContextSelectorSpecification>(
    nonemptySeparated(Parser<OmpTraitSetSelector>{}, ","))))

// Note: OmpContextSelector is a type alias.

// --- Parsers for clause modifiers -----------------------------------

TYPE_PARSER(construct<OmpAccessGroup>( //
    "CGROUP" >> pure(OmpAccessGroup::Value::Cgroup)))

TYPE_PARSER(construct<OmpAdjustOp>( //
    "NOTHING" >> pure(OmpAdjustOp::Value::Nothing) ||
    "NEED_DEVICE_PTR" >> pure(OmpAdjustOp::Value::Need_Device_Ptr)))

TYPE_PARSER(construct<OmpAlignment>(scalarIntExpr))

TYPE_PARSER(construct<OmpAlignModifier>( //
    "ALIGN" >> parenthesized(scalarIntExpr)))

TYPE_PARSER(construct<OmpAllocatorComplexModifier>(
    "ALLOCATOR" >> parenthesized(scalarIntExpr)))

TYPE_PARSER(construct<OmpAllocatorSimpleModifier>(scalarIntExpr))

TYPE_PARSER(construct<OmpAlwaysModifier>( //
    "ALWAYS" >> pure(OmpAlwaysModifier::Value::Always)))

TYPE_PARSER(construct<OmpAttachModifier::Value>(
    "ALWAYS" >> pure(OmpAttachModifier::Value::Always) ||
    "AUTO" >> pure(OmpAttachModifier::Value::Auto) ||
    "NEVER" >> pure(OmpAttachModifier::Value::Never)))

TYPE_PARSER(construct<OmpAttachModifier>( //
    "ATTACH" >> parenthesized(Parser<OmpAttachModifier::Value>{})))

TYPE_PARSER(construct<OmpAutomapModifier>(
    "AUTOMAP" >> pure(OmpAutomapModifier::Value::Automap)))

TYPE_PARSER(construct<OmpChunkModifier>( //
    "SIMD" >> pure(OmpChunkModifier::Value::Simd)))

TYPE_PARSER(construct<OmpCloseModifier>( //
    "CLOSE" >> pure(OmpCloseModifier::Value::Close)))

TYPE_PARSER(construct<OmpDeleteModifier>( //
    "DELETE" >> pure(OmpDeleteModifier::Value::Delete)))

TYPE_PARSER(construct<OmpDependenceType>(
    "SINK" >> pure(OmpDependenceType::Value::Sink) ||
    "SOURCE" >> pure(OmpDependenceType::Value::Source)))

TYPE_PARSER(construct<OmpDepinfoModifier>(
    Parser<common::OmpDependenceKind>{}, parenthesized(Parser<OmpObject>{})))

TYPE_PARSER(construct<OmpDeviceModifier>(
    "ANCESTOR" >> pure(OmpDeviceModifier::Value::Ancestor) ||
    "DEVICE_NUM" >> pure(OmpDeviceModifier::Value::Device_Num)))

TYPE_PARSER(construct<OmpDimsModifier>( //
    "DIMS" >> parenthesized(scalarIntConstantExpr)))

TYPE_PARSER(construct<OmpDirectiveNameModifier>(OmpDirectiveNameParser{}))

TYPE_PARSER(construct<OmpExpectation>( //
    "PRESENT" >> pure(OmpExpectation::Value::Present)))

TYPE_PARSER(construct<OmpFallbackModifier>("FALLBACK"_tok >>
    parenthesized( //
        "ABORT" >> pure(OmpFallbackModifier::Value::Abort) ||
        "DEFAULT_MEM" >> pure(OmpFallbackModifier::Value::Default_Mem) ||
        "NULL" >> pure(OmpFallbackModifier::Value::Null))))

TYPE_PARSER(construct<OmpInteropType>(
    "TARGETSYNC" >> pure(OmpInteropType::Value::Targetsync) ||
    "TARGET" >> pure(OmpInteropType::Value::Target)))

TYPE_PARSER(construct<OmpIteratorSpecifier>(
    // Using Parser<TypeDeclarationStmt> or Parser<EntityDecl> has the problem
    // that they will attempt to treat what follows the '=' as initialization.
    // There are several issues with that,
    // 1. integer :: i = 0:10 will be parsed as "integer :: i = 0", followed
    // by triplet ":10".
    // 2. integer :: j = i:10 will be flagged as an error because the
    // initializer 'i' must be constant (in declarations). In an iterator
    // specifier the 'j' is not an initializer and can be a variable.
    (applyFunction<TypeDeclarationStmt>(makeIterSpecDecl,
         Parser<DeclarationTypeSpec>{} / maybe("::"_tok),
         nonemptyList(Parser<ObjectName>{}) / "="_tok) ||
        applyFunction<TypeDeclarationStmt>(
            makeIterSpecDecl, nonemptyList(Parser<ObjectName>{}) / "="_tok)),
    subscriptTriplet))

// [5.0] 2.1.6 iterator -> iterator-specifier-list
TYPE_PARSER(construct<OmpIterator>( //
    "ITERATOR" >>
    parenthesized(nonemptyList(sourced(Parser<OmpIteratorSpecifier>{})))))

TYPE_PARSER(construct<OmpLastprivateModifier>(
    "CONDITIONAL" >> pure(OmpLastprivateModifier::Value::Conditional)))

// 2.15.3.7 LINEAR (linear-list: linear-step)
//          linear-list -> list | modifier(list)
//          linear-modifier -> REF | VAL | UVAL
TYPE_PARSER(construct<OmpLinearModifier>( //
    "REF" >> pure(OmpLinearModifier::Value::Ref) ||
    "VAL" >> pure(OmpLinearModifier::Value::Val) ||
    "UVAL" >> pure(OmpLinearModifier::Value::Uval)))

TYPE_PARSER(construct<OmpLinearStep>(scalarIntExpr))

TYPE_PARSER(construct<OmpLowerBound>(scalarIntExpr))

TYPE_PARSER(construct<OmpMapper>( //
    "MAPPER"_tok >> parenthesized(Parser<ObjectName>{})))

// map-type -> ALLOC | DELETE | FROM | RELEASE | STORAGE | TO | TOFROM
struct OmpMapTypeParser {
  using resultType = OmpMapType::Value;

  std::optional<resultType> Parse(ParseState &state) const {
    llvm::omp::Version version{
        state.userState()->langOptions().getOpenMPVersion()};
    if (version < 60) {
      auto parser{//
          "ALLOC" >> pure(OmpMapType::Value::Alloc) ||
          "DELETE" >> pure(OmpMapType::Value::Delete) ||
          "FROM" >> pure(OmpMapType::Value::From) ||
          "RELEASE" >> pure(OmpMapType::Value::Release) ||
          "STORAGE" >> pure(OmpMapType::Value::Storage) ||
          "TO"_id >> pure(OmpMapType::Value::To) ||
          "TOFROM" >> pure(OmpMapType::Value::Tofrom)};
      return parser.Parse(state);
    } else {
      auto parser{//
          "ALLOC" >> pure(OmpMapType::Value::Alloc) ||
          "FROM" >> pure(OmpMapType::Value::From) ||
          "RELEASE" >> pure(OmpMapType::Value::Release) ||
          "STORAGE" >> pure(OmpMapType::Value::Storage) ||
          "TO"_id >> pure(OmpMapType::Value::To) ||
          "TOFROM" >> pure(OmpMapType::Value::Tofrom)};
      return parser.Parse(state);
    }
  }
};

TYPE_PARSER(OmpMapTypeParser{})

struct OmpMapTypeModifierParser {
  using resultType = OmpMapTypeModifier::Value;

  std::optional<resultType> Parse(ParseState &state) const {
    llvm::omp::Version version{
        state.userState()->langOptions().getOpenMPVersion()};
    if (version < 60) {
      auto parser{//
          "ALWAYS" >> pure(OmpMapTypeModifier::Value::Always) ||
          "CLOSE" >> pure(OmpMapTypeModifier::Value::Close) ||
          "PRESENT" >> pure(OmpMapTypeModifier::Value::Present)};
      return parser.Parse(state);
    } else {
      // No longer in 6.0.
      return std::nullopt;
    }
  }
};

TYPE_PARSER(OmpMapTypeModifierParser{})

TYPE_PARSER(construct<OmpMemSpace>( //
    "MEMSPACE" >> parenthesized(scalarIntExpr)))

TYPE_PARSER(construct<OmpMotionModifier>( //
    "PRESENT" >> pure(OmpMotionModifier::Value::Present)))

TYPE_PARSER(construct<OmpOrderModifier>(
    "REPRODUCIBLE" >> pure(OmpOrderModifier::Value::Reproducible) ||
    "UNCONSTRAINED" >> pure(OmpOrderModifier::Value::Unconstrained)))

TYPE_PARSER(construct<OmpOrderingModifier>(
    "MONOTONIC" >> pure(OmpOrderingModifier::Value::Monotonic) ||
    "NONMONOTONIC" >> pure(OmpOrderingModifier::Value::Nonmonotonic) ||
    "SIMD" >> pure(OmpOrderingModifier::Value::Simd)))

TYPE_PARSER( //
    construct<OmpPreferenceSelector>("FR" >> parenthesized(indirect(expr))) ||
    construct<OmpPreferenceSelector>(
        "ATTR" >> parenthesized(nonemptyList(indirect(expr)))))

TYPE_PARSER( //
    construct<OmpPreferenceSpecification>(
        braced(nonemptyList(Parser<OmpPreferenceSelector>()))) ||
    construct<OmpPreferenceSpecification>(indirect(expr)))

TYPE_PARSER(construct<OmpPreferType>( //
    "PREFER_TYPE" >>
    parenthesized(nonemptyList(Parser<OmpPreferenceSpecification>{}))))

TYPE_PARSER(construct<OmpPrescriptiveness>(
    "STRICT" >> pure(OmpPrescriptiveness::Value::Strict)))

TYPE_PARSER(construct<OmpPresentModifier>( //
    "PRESENT" >> pure(OmpPresentModifier::Value::Present)))

TYPE_PARSER(construct<OmpReductionModifier>(
    "INSCAN" >> pure(OmpReductionModifier::Value::Inscan) ||
    "TASK" >> pure(OmpReductionModifier::Value::Task) ||
    "DEFAULT" >> pure(OmpReductionModifier::Value::Default)))

TYPE_PARSER(construct<OmpRefModifier>( //
    "REF_PTEE" >> pure(OmpRefModifier::Value::Ref_Ptee) ||
    "REF_PTR"_id >> pure(OmpRefModifier::Value::Ref_Ptr) ||
    "REF_PTR_PTEE" >> pure(OmpRefModifier::Value::Ref_Ptr_Ptee)))

TYPE_PARSER(construct<OmpSelfModifier>( //
    "SELF" >> pure(OmpSelfModifier::Value::Self)))

TYPE_PARSER(construct<OmpStepComplexModifier>( //
    "STEP" >> parenthesized(scalarIntExpr)))

TYPE_PARSER(construct<OmpStepSimpleModifier>(scalarIntExpr))

TYPE_PARSER(construct<OmpTaskDependenceType>(
    "DEPOBJ" >> pure(OmpTaskDependenceType::Value::Depobj) ||
    "IN"_id >> pure(OmpTaskDependenceType::Value::In) ||
    "INOUT"_id >> pure(OmpTaskDependenceType::Value::Inout) ||
    "INOUTSET"_id >> pure(OmpTaskDependenceType::Value::Inoutset) ||
    "MUTEXINOUTSET" >> pure(OmpTaskDependenceType::Value::Mutexinoutset) ||
    "OUT" >> pure(OmpTaskDependenceType::Value::Out)))

TYPE_PARSER(construct<OmpTraitsArray>( //
    "TRAITS" >> parenthesized(indirect(expr))))

TYPE_PARSER(construct<OmpVariableCategory>(
    "AGGREGATE" >> pure(OmpVariableCategory::Value::Aggregate) ||
    "ALL"_id >> pure(OmpVariableCategory::Value::All) ||
    "ALLOCATABLE" >> pure(OmpVariableCategory::Value::Allocatable) ||
    "POINTER" >> pure(OmpVariableCategory::Value::Pointer) ||
    "SCALAR" >> pure(OmpVariableCategory::Value::Scalar)))

TYPE_PARSER(construct<OmpxHoldModifier>( //
    "OMPX_HOLD" >> pure(OmpxHoldModifier::Value::Ompx_Hold)))

// This could be auto-generated.
TYPE_PARSER(
    sourced(construct<OmpAdjustArgsClause::Modifier>(Parser<OmpAdjustOp>{})))

TYPE_PARSER(
    sourced(construct<OmpAffinityClause::Modifier>(Parser<OmpIterator>{})))

TYPE_PARSER(
    sourced(construct<OmpAlignedClause::Modifier>(Parser<OmpAlignment>{})))

TYPE_PARSER(sourced(construct<OmpAllocateClause::Modifier>(sourced(
    construct<OmpAllocateClause::Modifier>(Parser<OmpAlignModifier>{}) ||
    construct<OmpAllocateClause::Modifier>(
        Parser<OmpAllocatorComplexModifier>{}) ||
    construct<OmpAllocateClause::Modifier>(
        Parser<OmpAllocatorSimpleModifier>{})))))

TYPE_PARSER(sourced(
    construct<OmpDefaultmapClause::Modifier>(Parser<OmpVariableCategory>{})))

TYPE_PARSER(
    sourced(construct<OmpDoacross::Modifier>(Parser<OmpDependenceType>{})))

TYPE_PARSER(sourced( //
    construct<OmpDependClause::TaskDep::Modifier>(Parser<OmpIterator>{}) ||
    construct<OmpDependClause::TaskDep::Modifier>(
        Parser<OmpTaskDependenceType>{})))

TYPE_PARSER( //
    sourced(construct<OmpDynGroupprivateClause::Modifier>(
        Parser<OmpAccessGroup>{})) ||
    sourced(construct<OmpDynGroupprivateClause::Modifier>(
        Parser<OmpFallbackModifier>{})))

TYPE_PARSER(
    sourced(construct<OmpDeviceClause::Modifier>(Parser<OmpDeviceModifier>{})))

TYPE_PARSER(
    sourced(construct<OmpEnterClause::Modifier>(Parser<OmpAutomapModifier>{})))

template <typename MotionClause> struct OmpMotionClauseModifierParser {
  using resultType = typename MotionClause::Modifier;

  std::optional<resultType> Parse(ParseState &state) const {
    llvm::omp::Version version{
        state.userState()->langOptions().getOpenMPVersion()};
    if (version <= 51) {
      auto motion{sourced(construct<resultType>(Parser<OmpMotionModifier>{}))};
      if (auto &&result{attempt(motion).Parse(state)}) {
        return std::move(result);
      }
    } else if (version == 52) {
      auto expect{sourced(construct<resultType>(Parser<OmpExpectation>{}))};
      if (auto &&result{attempt(expect).Parse(state)}) {
        return std::move(result);
      }
    }
    auto parser{sourced( //
        construct<resultType>(Parser<OmpPresentModifier>{}) ||
        construct<resultType>(Parser<OmpMapper>{}) ||
        construct<resultType>(Parser<OmpIterator>{}))};
    return parser.Parse(state);
  }
};

TYPE_PARSER(OmpMotionClauseModifierParser<OmpFromClause>{})
TYPE_PARSER(OmpMotionClauseModifierParser<OmpToClause>{})

TYPE_PARSER(sourced(
    construct<OmpGrainsizeClause::Modifier>(Parser<OmpPrescriptiveness>{})))

TYPE_PARSER(sourced(
    construct<OmpIfClause::Modifier>(Parser<OmpDirectiveNameModifier>{})))

TYPE_PARSER(sourced(
    // Try interop-type first, since prefer-type can take arbitrary strings.
    construct<OmpInitClause::Modifier>(Parser<OmpInteropType>{}) ||
    construct<OmpInitClause::Modifier>(Parser<OmpPreferType>{}) ||
    construct<OmpInitClause::Modifier>(Parser<OmpDepinfoModifier>{})))

TYPE_PARSER(sourced(construct<OmpInReductionClause::Modifier>(
    Parser<OmpReductionIdentifier>{})))

TYPE_PARSER(sourced(construct<OmpLastprivateClause::Modifier>(
    Parser<OmpLastprivateModifier>{})))

struct OmpLinearClauseModifierParser {
  using resultType = OmpLinearClause::Modifier;

  std::optional<resultType> Parse(ParseState &state) const {
    llvm::omp::Version version{
        state.userState()->langOptions().getOpenMPVersion()};
    if (version < 52) {
      auto parser{sourced( //
          construct<resultType>(Parser<OmpLinearModifier>{}) ||
          construct<resultType>(Parser<OmpLinearStep>{}))};
      return parser.Parse(state);
    } else {
      auto parser{sourced( //
          construct<resultType>(Parser<OmpLinearModifier>{}) ||
          construct<resultType>(Parser<OmpStepComplexModifier>{}) ||
          construct<resultType>(Parser<OmpStepSimpleModifier>{}))};
      return parser.Parse(state);
    }
  }
};

TYPE_PARSER(OmpLinearClauseModifierParser{})

TYPE_PARSER(sourced(construct<OmpMapClause::Modifier>(
    // Try the two custom parsers first.
    construct<OmpMapClause::Modifier>(OmpMapTypeParser{}) ||
    construct<OmpMapClause::Modifier>(OmpMapTypeModifierParser{}) ||
    construct<OmpMapClause::Modifier>(Parser<OmpAlwaysModifier>{}) ||
    construct<OmpMapClause::Modifier>(Parser<OmpAttachModifier>{}) ||
    construct<OmpMapClause::Modifier>(Parser<OmpCloseModifier>{}) ||
    construct<OmpMapClause::Modifier>(Parser<OmpDeleteModifier>{}) ||
    construct<OmpMapClause::Modifier>(Parser<OmpIterator>{}) ||
    construct<OmpMapClause::Modifier>(Parser<OmpMapper>{}) ||
    construct<OmpMapClause::Modifier>(Parser<OmpPresentModifier>{}) ||
    construct<OmpMapClause::Modifier>(Parser<OmpRefModifier>{}) ||
    construct<OmpMapClause::Modifier>(Parser<OmpSelfModifier>{}) ||
    construct<OmpMapClause::Modifier>(Parser<OmpxHoldModifier>{}))))

TYPE_PARSER(
    sourced(construct<OmpOrderClause::Modifier>(Parser<OmpOrderModifier>{})))

TYPE_PARSER(sourced(
    construct<OmpNumTasksClause::Modifier>(Parser<OmpPrescriptiveness>{})))

TYPE_PARSER(sourced( //
    construct<OmpNumTeamsClause::Modifier>(Parser<OmpDimsModifier>{}) ||
    construct<OmpNumTeamsClause::Modifier>(Parser<OmpLowerBound>{})))

TYPE_PARSER(sourced(
    construct<OmpNumThreadsClause::Modifier>(Parser<OmpDimsModifier>{})))

TYPE_PARSER(sourced(construct<OmpReductionClause::Modifier>(sourced(
    construct<OmpReductionClause::Modifier>(Parser<OmpReductionModifier>{}) ||
    construct<OmpReductionClause::Modifier>(
        Parser<OmpReductionIdentifier>{})))))

TYPE_PARSER(sourced(construct<OmpScheduleClause::Modifier>(sourced(
    construct<OmpScheduleClause::Modifier>(Parser<OmpChunkModifier>{}) ||
    construct<OmpScheduleClause::Modifier>(Parser<OmpOrderingModifier>{})))))

TYPE_PARSER(sourced(construct<OmpTaskReductionClause::Modifier>(
    Parser<OmpReductionIdentifier>{})))

TYPE_PARSER(sourced(
    construct<OmpThreadLimitClause::Modifier>(Parser<OmpDimsModifier>{})))

TYPE_PARSER(sourced(construct<OmpUsesAllocatorsClause::AllocatorSpec::Modifier>(
    sourced(construct<OmpUsesAllocatorsClause::AllocatorSpec::Modifier>(
                Parser<OmpMemSpace>{}) ||
        construct<OmpUsesAllocatorsClause::AllocatorSpec::Modifier>(
            Parser<OmpTraitsArray>{})))))

TYPE_PARSER(sourced(construct<OmpWhenClause::Modifier>( //
    Parser<OmpContextSelector>{})))

TYPE_PARSER(construct<OmpAppendArgsClause::OmpAppendOp>(
    "INTEROP" >> parenthesized(nonemptyList(Parser<OmpInteropType>{}))))

TYPE_PARSER(
    sourced(construct<OmpApplyClause::Modifier>(Parser<OmpLoopModifier>{})))

TYPE_PARSER(sourced(construct<OmpLoopModifier>(
    "FUSED" >> pure(llvm::omp::LoopModifier::OMPLM_fused) ||
        "GRID" >> pure(llvm::omp::LoopModifier::OMPLM_grid) ||
        "IDENTITY" >> pure(llvm::omp::LoopModifier::OMPLM_identity) ||
        "INTERCHANGED" >> pure(llvm::omp::LoopModifier::OMPLM_interchanged) ||
        "INTRATILE" >> pure(llvm::omp::LoopModifier::OMPLM_intratile) ||
        "OFFSETS" >> pure(llvm::omp::LoopModifier::OMPLM_offsets) ||
        "REVERSED" >> pure(llvm::omp::LoopModifier::OMPLM_reversed) ||
        "SPLIT" >> pure(llvm::omp::LoopModifier::OMPLM_split) ||
        "UNROLLED" >> pure(llvm::omp::LoopModifier::OMPLM_unrolled),
    maybe(parenthesized(nonemptyList(scalarIntConstantExpr))))))

// --- Parsers for clauses --------------------------------------------

// Declaration of the ODS parser. This type must be complete for some of
// the clause parsers.
struct OmpDirectiveSpecificationParser {
  using resultType = OmpDirectiveSpecification;
  constexpr OmpDirectiveSpecificationParser(bool allowCommas = true)
      : allowCommas_(allowCommas) {}

  std::optional<resultType> Parse(ParseState &state) const;

private:
  const bool allowCommas_;
};

/// `MOBClause` is a clause that has a
///   std::tuple<Modifiers, OmpObjectList, bool>.
/// Helper function to create a typical modifiers-objects clause, where the
/// commas separating individual modifiers are optional, and the clause
/// contains a bool member to indicate whether it was fully comma-separated
/// or not.
template <bool CommaSeparated, typename MOBClause>
static inline MOBClause makeMobClause(
    std::list<typename MOBClause::Modifier> &&mods, OmpObjectList &&objs) {
  if (!mods.empty()) {
    return MOBClause{std::move(mods), std::move(objs), CommaSeparated};
  } else {
    using ListTy = std::list<typename MOBClause::Modifier>;
    return MOBClause{std::optional<ListTy>{}, std::move(objs), CommaSeparated};
  }
}

TYPE_PARSER(construct<OmpAbsentClause>(many(maybe(","_tok) >>
    construct<llvm::omp::Directive>(unwrap(OmpDirectiveNameParser{})))))

TYPE_PARSER(construct<OmpAdjustArgsClause>(
    maybe(nonemptyList(Parser<OmpAdjustArgsClause::Modifier>{}) / ":"),
    Parser<OmpObjectList>{}))

// [5.0] 2.10.1 affinity([aff-modifier:] locator-list)
//              aff-modifier: interator-modifier
TYPE_PARSER(construct<OmpAffinityClause>(
    maybe(nonemptyList(Parser<OmpAffinityClause::Modifier>{}) / ":"),
    Parser<OmpObjectList>{}))

TYPE_PARSER(construct<OmpAlignClause>(scalarIntConstantExpr))

// 2.8.1 ALIGNED (list: alignment)
TYPE_PARSER(construct<OmpAlignedClause>(Parser<OmpObjectList>{},
    maybe(":" >> nonemptyList(Parser<OmpAlignedClause::Modifier>{}))))

// OMP 5.0 2.11.4 allocate-clause -> ALLOCATE ([allocator:] variable-name-list)
// OMP 5.2 2.13.4 allocate-clause -> ALLOCATE ([allocate-modifier
//                                   [, allocate-modifier] :]
//                                   variable-name-list)
//                allocate-modifier -> allocator | align
TYPE_PARSER(construct<OmpAllocateClause>(
    maybe(nonemptyList(Parser<OmpAllocateClause::Modifier>{}) / ":"),
    Parser<OmpObjectList>{}))

TYPE_PARSER(construct<OmpAppendArgsClause>(
    nonemptyList(Parser<OmpAppendArgsClause::OmpAppendOp>{})))

TYPE_PARSER(construct<OmpApplyClause>(
    maybe(nonemptyList(Parser<OmpApplyClause::Modifier>{} / ":")),
    nonemptyList(OmpDirectiveSpecificationParser(/*allowCommas=*/false))))

TYPE_PARSER(construct<OmpAtClause>(
    "EXECUTION" >> pure(OmpAtClause::ActionTime::Execution) ||
    "COMPILATION" >> pure(OmpAtClause::ActionTime::Compilation)))

// 2.4 Requires construct [OpenMP 5.0]
//        atomic-default-mem-order-clause ->
//                               acq_rel
//                               acquire
//                               relaxed
//                               release
//                               seq_cst
TYPE_PARSER(construct<OmpAtomicDefaultMemOrderClause>(
    Parser<common::OmpMemoryOrderType>{}))

// OMP 5.2 11.7.1 BIND ( PARALLEL | TEAMS | THREAD )
TYPE_PARSER(construct<OmpBindClause>(
    "PARALLEL" >> pure(OmpBindClause::Binding::Parallel) ||
    "TEAMS" >> pure(OmpBindClause::Binding::Teams) ||
    "THREAD" >> pure(OmpBindClause::Binding::Thread)))

TYPE_PARSER(construct<OmpCancellationConstructTypeClause>(
    OmpDirectiveNameParser{}, maybe(parenthesized(scalarLogicalExpr))))

TYPE_PARSER(construct<OmpCombinerClause>(Parser<OmpCombinerExpression>{}))

TYPE_PARSER(construct<OmpContainsClause>(many(maybe(","_tok) >>
    construct<llvm::omp::Directive>(unwrap(OmpDirectiveNameParser{})))))

// 2.15.3.1 DEFAULT (PRIVATE | FIRSTPRIVATE | SHARED | NONE)
TYPE_PARSER(construct<OmpDefaultClause::DataSharingAttribute>(
    "PRIVATE" >> pure(OmpDefaultClause::DataSharingAttribute::Private) ||
    "FIRSTPRIVATE" >>
        pure(OmpDefaultClause::DataSharingAttribute::Firstprivate) ||
    "SHARED" >> pure(OmpDefaultClause::DataSharingAttribute::Shared) ||
    "NONE" >> pure(OmpDefaultClause::DataSharingAttribute::None)))

TYPE_PARSER(construct<OmpDefaultClause>(
    Parser<OmpDefaultClause::DataSharingAttribute>{}))

// [OpenMP 5.0]
// 2.19.7.2 defaultmap(implicit-behavior[:variable-category])
//  implicit-behavior -> ALLOC | TO | FROM | TOFROM | FIRSRTPRIVATE | NONE |
//  DEFAULT | PRESENT
//  variable-category -> ALL | SCALAR | AGGREGATE | ALLOCATABLE | POINTER
TYPE_PARSER(construct<OmpDefaultmapClause>(
    construct<OmpDefaultmapClause::ImplicitBehavior>(
        "ALLOC" >> pure(OmpDefaultmapClause::ImplicitBehavior::Alloc) ||
        "TO"_id >> pure(OmpDefaultmapClause::ImplicitBehavior::To) ||
        "FROM" >> pure(OmpDefaultmapClause::ImplicitBehavior::From) ||
        "TOFROM" >> pure(OmpDefaultmapClause::ImplicitBehavior::Tofrom) ||
        "FIRSTPRIVATE" >>
            pure(OmpDefaultmapClause::ImplicitBehavior::Firstprivate) ||
        "NONE" >> pure(OmpDefaultmapClause::ImplicitBehavior::None) ||
        "DEFAULT" >> pure(OmpDefaultmapClause::ImplicitBehavior::Default) ||
        "PRESENT" >> pure(OmpDefaultmapClause::ImplicitBehavior::Present)),
    maybe(":" >> nonemptyList(Parser<OmpDefaultmapClause::Modifier>{}))))

TYPE_PARSER(construct<OmpDefaultVariantClause>( //
    indirect(OmpStylizedInstanceCreator(
        OmpDirectiveSpecificationParser(/*allowCommas=*/false)))))

// iteration-offset -> +/- non-negative-constant-expr
TYPE_PARSER(construct<OmpIterationOffset>(
    Parser<DefinedOperator>{}, scalarIntConstantExpr))

// iteration -> iteration-variable [+/- nonnegative-scalar-integer-constant]
TYPE_PARSER(
    sourced(construct<OmpIteration>(name, maybe(Parser<OmpIterationOffset>{}))))

TYPE_PARSER(construct<OmpIterationVector>(nonemptyList(Parser<OmpIteration>{})))

struct OmpDoacrossParser {
  using resultType = OmpDoacross;

  std::optional<resultType> Parse(ParseState &state) const {
    auto modifier{nonemptyList(Parser<OmpDoacross::Modifier>{})};
    if (auto &&modList{modifier.Parse(state)}) {
      if (attempt(":"_tok).Parse(state)) {
        auto vector{Parser<OmpIterationVector>{}};
        if (auto &&iterVec{attempt(vector).Parse(state)}) {
          return OmpDoacross{std::move(*modList), std::move(*iterVec)};
        }
      }
      return OmpDoacross{
          std::move(*modList), std::optional<OmpIterationVector>{}};
    }
    return std::nullopt;
  }
};

TYPE_PARSER(construct<OmpDoacross>(OmpDoacrossParser{}))

TYPE_CONTEXT_PARSER("Omp Depend clause"_en_US,
    construct<OmpDependClause>(
        // Try to parse OmpDoacross first, because TaskDep will succeed on
        // "sink: xxx", interpreting it to not have any modifiers, and "sink"
        // being an OmpObject. Parsing of the TaskDep variant will stop right
        // after the "sink", leaving the ": xxx" unvisited.
        construct<OmpDependClause>(Parser<OmpDoacross>{}) ||
        // Parse TaskDep after Doacross.
        construct<OmpDependClause>(construct<OmpDependClause::TaskDep>(
            maybe(nonemptyList(Parser<OmpDependClause::TaskDep::Modifier>{}) /
                ": "),
            Parser<OmpObjectList>{}))))

// OpenMPv5.2 12.5.2 detach-clause -> DETACH (event-handle)
TYPE_PARSER(construct<OmpDetachClause>(Parser<OmpObject>{}))

// device([ device-modifier :] scalar-integer-expression)
TYPE_PARSER(construct<OmpDeviceClause>(
    maybe(nonemptyList(Parser<OmpDeviceClause::Modifier>{}) / ":"),
    scalarIntExpr))

// device_type(any | host | nohost)
TYPE_PARSER(construct<OmpDeviceTypeClause>(
    "ANY" >> pure(OmpDeviceTypeClause::DeviceTypeDescription::Any) ||
    "HOST" >> pure(OmpDeviceTypeClause::DeviceTypeDescription::Host) ||
    "NOHOST" >> pure(OmpDeviceTypeClause::DeviceTypeDescription::Nohost)))

TYPE_CONTEXT_PARSER("Omp Doacross clause"_en_US,
    construct<OmpDoacrossClause>(Parser<OmpDoacross>{}))

TYPE_PARSER(construct<OmpDynGroupprivateClause>(
    maybe(nonemptyList(Parser<OmpDynGroupprivateClause::Modifier>{}) / ":"),
    scalarIntExpr))

TYPE_PARSER(construct<OmpEnterClause>(
    maybe(nonemptyList(Parser<OmpEnterClause::Modifier>{}) / ":"),
    Parser<OmpObjectList>{}))

TYPE_PARSER(construct<OmpFailClause>(Parser<common::OmpMemoryOrderType>{}))

TYPE_PARSER(construct<OmpFromClause>(
    applyFunction<OmpFromClause>(makeMobClause<true>,
        modifierList<OmpFromClause>(","_tok), Parser<OmpObjectList>{}) ||
    applyFunction<OmpFromClause>(makeMobClause<false>,
        modifierList<OmpFromClause>(maybe(","_tok)), Parser<OmpObjectList>{})))

// OMP 5.2 12.6.1 grainsize([ prescriptiveness :] scalar-integer-expression)
TYPE_PARSER(construct<OmpGrainsizeClause>(
    maybe(nonemptyList(Parser<OmpGrainsizeClause::Modifier>{}) / ":"),
    scalarIntExpr))

TYPE_PARSER(construct<OmpGraphIdClause>(scalarIntExpr))

TYPE_PARSER(construct<OmpGraphResetClause>(scalarLogicalExpr))

TYPE_PARSER(construct<OmpHintClause>(scalarIntConstantExpr))

TYPE_PARSER(construct<OmpHoldsClause>(indirect(expr)))

// 2.12 IF (directive-name-modifier: scalar-logical-expr)
TYPE_PARSER(construct<OmpIfClause>(
    maybe(nonemptyList(Parser<OmpIfClause::Modifier>{}) / ":"),
    scalarLogicalExpr))

// init clause
TYPE_PARSER(construct<OmpInitClause>(
    maybe(nonemptyList(Parser<OmpInitClause::Modifier>{}) / ":"),
    Parser<OmpObject>{}))

// OMP 5.0 2.19.5.6 IN_REDUCTION (reduction-identifier: variable-name-list)
TYPE_PARSER(construct<OmpInReductionClause>(
    maybe(nonemptyList(Parser<OmpInReductionClause::Modifier>{}) / ":"),
    Parser<OmpObjectList>{}))

// OMP 5.0 2.19.4.5 LASTPRIVATE ([lastprivate-modifier :] list)
TYPE_PARSER(construct<OmpLastprivateClause>(
    maybe(nonemptyList(Parser<OmpLastprivateClause::Modifier>{}) / ":"),
    Parser<OmpObjectList>{}))

OmpLinearClause makeLinearFromOldSyntax(OmpLinearClause::Modifier &&lm,
    OmpObjectList &&objs, std::optional<OmpLinearClause::Modifier> &&ssm) {
  std::list<OmpLinearClause::Modifier> mods;
  mods.emplace_back(std::move(lm));
  if (ssm) {
    mods.emplace_back(std::move(*ssm));
  }
  return OmpLinearClause{std::move(objs),
      mods.empty() ? decltype(mods){} : std::move(mods),
      /*PostModified=*/false};
}

TYPE_PARSER(
    // Parse the "modifier(x)" first, because syntacticaly it will match
    // an array element (i.e. a list item).
    // LINEAR(linear-modifier(list) [: linear-step])
    construct<OmpLinearClause>( //
        applyFunction<OmpLinearClause>(makeLinearFromOldSyntax,
            SpecificModifierParser<OmpLinearModifier, OmpLinearClause>{},
            parenthesized(Parser<OmpObjectList>{}),
            maybe(":"_tok >>
                (SpecificModifierParser<OmpLinearStep, OmpLinearClause>{} ||
                    SpecificModifierParser<OmpStepSimpleModifier,
                        OmpLinearClause>{})))) ||
    // LINEAR(list [: modifiers])
    construct<OmpLinearClause>( //
        Parser<OmpObjectList>{},
        maybe(":"_tok >> nonemptyList(OmpLinearClauseModifierParser{})),
        /*PostModified=*/pure(true)))

TYPE_PARSER(construct<OmpLooprangeClause>(
    scalarIntConstantExpr, "," >> scalarIntConstantExpr))

TYPE_PARSER(construct<OmpMapClause>(
    applyFunction<OmpMapClause>(makeMobClause<true>,
        modifierList<OmpMapClause>(","_tok), Parser<OmpObjectList>{}) ||
    applyFunction<OmpMapClause>(makeMobClause<false>,
        modifierList<OmpMapClause>(maybe(","_tok)), Parser<OmpObjectList>{})))

TYPE_PARSER(construct<OmpMatchClause>(
    Parser<traits::OmpContextSelectorSpecification>{}))

TYPE_PARSER(construct<OmpMessageClause>(expr))

TYPE_PARSER(construct<OmpNoOpenMPClause>(scalarLogicalConstantExpr))

// OMP 5.2 12.6.2 num_tasks([ prescriptiveness :] scalar-integer-expression)
TYPE_PARSER(construct<OmpNumTasksClause>(
    maybe(nonemptyList(Parser<OmpNumTasksClause::Modifier>{}) / ":"),
    scalarIntExpr))

TYPE_PARSER(construct<OmpNumTeamsClause>(
    maybe(nonemptyList(Parser<OmpNumTeamsClause::Modifier>{}) / ":"),
    nonemptyList(scalarIntExpr)))

TYPE_PARSER(construct<OmpNumThreadsClause>(
    maybe(nonemptyList(Parser<OmpNumThreadsClause::Modifier>{}) / ":"),
    nonemptyList(scalarIntExpr)))

TYPE_PARSER(construct<OmpOrderClause>(
    maybe(nonemptyList(Parser<OmpOrderClause::Modifier>{}) / ":"),
    "CONCURRENT" >> pure(OmpOrderClause::Ordering::Concurrent)))

TYPE_PARSER(construct<OmpOtherwiseClause>( //
    maybe(indirect(OmpStylizedInstanceCreator(
        OmpDirectiveSpecificationParser(/*allowCommas=*/false))))))

// 2.5 PROC_BIND (MASTER | CLOSE | PRIMARY | SPREAD)
TYPE_PARSER(construct<OmpProcBindClause>(
    "CLOSE" >> pure(OmpProcBindClause::AffinityPolicy::Close) ||
    "MASTER" >> pure(OmpProcBindClause::AffinityPolicy::Master) ||
    "PRIMARY" >> pure(OmpProcBindClause::AffinityPolicy::Primary) ||
    "SPREAD" >> pure(OmpProcBindClause::AffinityPolicy::Spread)))

TYPE_PARSER(construct<OmpReductionClause>(
    maybe(nonemptyList(Parser<OmpReductionClause::Modifier>{}) / ":"),
    Parser<OmpObjectList>{}))

TYPE_PARSER(construct<OmpReplayableClause>(scalarLogicalConstantExpr))

TYPE_PARSER(construct<OmpScheduleClause::Kind>(
    "STATIC" >> pure(OmpScheduleClause::Kind::Static) ||
    "DYNAMIC" >> pure(OmpScheduleClause::Kind::Dynamic) ||
    "GUIDED" >> pure(OmpScheduleClause::Kind::Guided) ||
    "AUTO" >> pure(OmpScheduleClause::Kind::Auto) ||
    "RUNTIME" >> pure(OmpScheduleClause::Kind::Runtime)))

TYPE_PARSER(construct<OmpScheduleClause>(
    maybe(nonemptyList(Parser<OmpScheduleClause::Modifier>{}) / ":"),
    Parser<OmpScheduleClause::Kind>{}, maybe("," >> scalarIntExpr)))

TYPE_PARSER(construct<OmpSeverityClause>(
    "FATAL" >> pure(OmpSeverityClause::SevLevel::Fatal) ||
    "WARNING" >> pure(OmpSeverityClause::SevLevel::Warning)))

TYPE_PARSER(construct<OmpTaskReductionClause>(
    maybe(nonemptyList(Parser<OmpTaskReductionClause::Modifier>{}) / ":"),
    Parser<OmpObjectList>{}))

TYPE_PARSER(construct<OmpThreadLimitClause>(
    maybe(nonemptyList(Parser<OmpThreadLimitClause::Modifier>{}) / ":"),
    nonemptyList(scalarIntExpr)))

TYPE_PARSER(construct<OmpThreadsetClause>(
    "OMP_POOL" >> pure(OmpThreadsetClause::ThreadsetPolicy::Omp_Pool) ||
    "OMP_TEAM" >> pure(OmpThreadsetClause::ThreadsetPolicy::Omp_Team)))

TYPE_PARSER(construct<OmpToClause>(
    applyFunction<OmpToClause>(makeMobClause<true>,
        modifierList<OmpToClause>(","_tok), Parser<OmpObjectList>{}) ||
    applyFunction<OmpToClause>(makeMobClause<false>,
        modifierList<OmpToClause>(maybe(","_tok)), Parser<OmpObjectList>{})))

TYPE_PARSER(construct<OmpTransparentClause>(scalarIntExpr))

TYPE_PARSER( //
    construct<OmpUpdateDependObjectsClause>(
        parenthesized(Parser<OmpDependenceType>{})) ||
    construct<OmpUpdateDependObjectsClause>(
        parenthesized(Parser<OmpTaskDependenceType>{})))

// The deprecated "allocator[(traits-array)]" form is normalized into the 5.2
// representation so that both surface syntaxes share one parse tree shape.
static OmpUsesAllocatorsClause::AllocatorSpec makeLegacyAllocatorSpec(
    Name &&name, common::Indirection<Expr> &&traits) {
  using AllocatorSpec = OmpUsesAllocatorsClause::AllocatorSpec;
  CharBlock traitsSource{traits.value().source};
  AllocatorSpec::Modifier mod{OmpTraitsArray{std::move(traits)}};
  mod.source = traitsSource;
  std::list<AllocatorSpec::Modifier> mods;
  mods.emplace_back(std::move(mod));

  CharBlock allocatorSource{name.source};
  Expr allocator{Designator{DataRef{std::move(name)}}};
  allocator.source = allocatorSource;
  return AllocatorSpec{std::move(mods),
      ScalarIntExpr{IntExpr{common::Indirection<Expr>{std::move(allocator)}}},
      /*IsLegacySyntax=*/true};
}

static OmpUsesAllocatorsClause::AllocatorSpec makeCanonicalAllocatorSpec(
    std::list<OmpUsesAllocatorsClause::AllocatorSpec::Modifier> &&mods,
    ScalarIntExpr &&allocator) {
  return OmpUsesAllocatorsClause::AllocatorSpec{
      std::move(mods), std::move(allocator), /*IsLegacySyntax=*/false};
}

// Parse "modifier...: allocator" first: a modifier list is followed by a
// colon, which neither of the other two forms can contain.
TYPE_PARSER(sourced( //
    applyFunction<OmpUsesAllocatorsClause::AllocatorSpec>(
        makeCanonicalAllocatorSpec,
        nonemptyList(
            Parser<OmpUsesAllocatorsClause::AllocatorSpec::Modifier>{}) /
            ":",
        scalarIntExpr) ||
    // Parse the deprecated "allocator(traits-array)" before a bare allocator,
    // because it is also syntactically an array element reference.
    applyFunction<OmpUsesAllocatorsClause::AllocatorSpec>(
        makeLegacyAllocatorSpec, Parser<Name>{},
        parenthesized(indirect(expr))) ||
    construct<OmpUsesAllocatorsClause::AllocatorSpec>(
        pure<std::optional<
            std::list<OmpUsesAllocatorsClause::AllocatorSpec::Modifier>>>(),
        scalarIntExpr, pure(false))))

TYPE_PARSER(construct<OmpUsesAllocatorsClause>(
    nonemptyList(Parser<OmpUsesAllocatorsClause::AllocatorSpec>{})))

TYPE_PARSER(construct<OmpWhenClause>(
    maybe(nonemptyList(Parser<OmpWhenClause::Modifier>{}) / ":"),
    maybe(indirect(OmpStylizedInstanceCreator(
        OmpDirectiveSpecificationParser(/*allowCommas=*/false))))))

TYPE_PARSER( //
    "ABSENT" >> construct<OmpClause>(construct<OmpClause::Absent>(
                    parenthesized(Parser<OmpAbsentClause>{}))) ||
    "ACQUIRE" >> construct<OmpClause>(construct<OmpClause::Acquire>()) ||
    "ACQ_REL" >> construct<OmpClause>(construct<OmpClause::AcqRel>()) ||
    "ADJUST_ARGS" >> construct<OmpClause>(construct<OmpClause::AdjustArgs>(
                         parenthesized(Parser<OmpAdjustArgsClause>{}))) ||
    "AFFINITY" >> construct<OmpClause>(construct<OmpClause::Affinity>(
                      parenthesized(Parser<OmpAffinityClause>{}))) ||
    "ALIGN" >> construct<OmpClause>(construct<OmpClause::Align>(
                   parenthesized(Parser<OmpAlignClause>{}))) ||
    "ALIGNED" >> construct<OmpClause>(construct<OmpClause::Aligned>(
                     parenthesized(Parser<OmpAlignedClause>{}))) ||
    "ALLOCATE" >> construct<OmpClause>(construct<OmpClause::Allocate>(
                      parenthesized(Parser<OmpAllocateClause>{}))) ||
    "APPEND_ARGS" >> construct<OmpClause>(construct<OmpClause::AppendArgs>(
                         parenthesized(Parser<OmpAppendArgsClause>{}))) ||
    "APPLY" >> construct<OmpClause>(construct<OmpClause::Apply>(
                   parenthesized(Parser<OmpApplyClause>{}))) ||
    "ALLOCATOR" >> construct<OmpClause>(construct<OmpClause::Allocator>(
                       parenthesized(scalarIntExpr))) ||
    "AT" >> construct<OmpClause>(construct<OmpClause::At>(
                parenthesized(Parser<OmpAtClause>{}))) ||
    "ATOMIC_DEFAULT_MEM_ORDER" >>
        construct<OmpClause>(construct<OmpClause::AtomicDefaultMemOrder>(
            parenthesized(Parser<OmpAtomicDefaultMemOrderClause>{}))) ||
    "BIND" >> construct<OmpClause>(construct<OmpClause::Bind>(
                  parenthesized(Parser<OmpBindClause>{}))) ||
    "CAPTURE" >> construct<OmpClause>(construct<OmpClause::Capture>()) ||
    "COLLAPSE" >> construct<OmpClause>(construct<OmpClause::Collapse>(
                      parenthesized(scalarIntConstantExpr))) ||
    "COMBINER" >> construct<OmpClause>(construct<OmpClause::Combiner>(
                      parenthesized(Parser<OmpCombinerClause>{}))) ||
    "COMPARE" >> construct<OmpClause>(construct<OmpClause::Compare>()) ||
    "CONTAINS" >> construct<OmpClause>(construct<OmpClause::Contains>(
                      parenthesized(Parser<OmpContainsClause>{}))) ||
    "COPYIN" >> construct<OmpClause>(construct<OmpClause::Copyin>(
                    parenthesized(Parser<OmpObjectList>{}))) ||
    "COPYPRIVATE" >> construct<OmpClause>(construct<OmpClause::Copyprivate>(
                         (parenthesized(Parser<OmpObjectList>{})))) ||
    "DEFAULT"_id >>
        // Default or DefaultVariant depending on the argument.
        (construct<OmpClause>(construct<OmpClause::Default>(
             parenthesized(Parser<OmpDefaultClause>{}))) ||
            construct<OmpClause>(construct<OmpClause::DefaultVariant>(
                parenthesized(Parser<OmpDefaultVariantClause>{})))) ||
    "DEFAULTMAP" >> construct<OmpClause>(construct<OmpClause::Defaultmap>(
                        parenthesized(Parser<OmpDefaultmapClause>{}))) ||
    "DEPEND" >> construct<OmpClause>(construct<OmpClause::Depend>(
                    parenthesized(Parser<OmpDependClause>{}))) ||
    "DEPTH" >> construct<OmpClause>(construct<OmpClause::Depth>(
                   parenthesized(scalarIntConstantExpr))) ||
    "DESTROY" >>
        construct<OmpClause>(construct<OmpClause::Destroy>(maybe(parenthesized(
            construct<OmpDestroyClause>(Parser<OmpObject>{}))))) ||
    "DEVICE" >> construct<OmpClause>(construct<OmpClause::Device>(
                    parenthesized(Parser<OmpDeviceClause>{}))) ||
    "DEVICE_SAFESYNC" >>
        construct<OmpClause>(construct<OmpClause::DeviceSafesync>(
            maybe(parenthesized(scalarLogicalConstantExpr)))) ||
    "DEVICE_TYPE" >> construct<OmpClause>(construct<OmpClause::DeviceType>(
                         parenthesized(Parser<OmpDeviceTypeClause>{}))) ||
    "DIST_SCHEDULE" >>
        construct<OmpClause>(construct<OmpClause::DistSchedule>(
            parenthesized("STATIC" >> maybe("," >> scalarIntExpr)))) ||
    "DOACROSS" >>
        construct<OmpClause>(parenthesized(Parser<OmpDoacrossClause>{})) ||
    "DYNAMIC_ALLOCATORS" >>
        construct<OmpClause>(construct<OmpClause::DynamicAllocators>(
            maybe(parenthesized(scalarLogicalConstantExpr)))) ||
    "DYN_GROUPPRIVATE" >>
        construct<OmpClause>(construct<OmpClause::DynGroupprivate>(
            parenthesized(Parser<OmpDynGroupprivateClause>{}))) ||
    "ENTER" >> construct<OmpClause>(construct<OmpClause::Enter>(
                   parenthesized(Parser<OmpEnterClause>{}))) ||
    "EXCLUSIVE" >> construct<OmpClause>(construct<OmpClause::Exclusive>(
                       parenthesized(Parser<OmpObjectList>{}))) ||
    "FAIL" >> construct<OmpClause>(construct<OmpClause::Fail>(
                  parenthesized(Parser<OmpFailClause>{}))) ||
    "FILTER" >> construct<OmpClause>(construct<OmpClause::Filter>(
                    parenthesized(scalarIntExpr))) ||
    "FINAL" >> construct<OmpClause>(construct<OmpClause::Final>(
                   parenthesized(scalarLogicalExpr))) ||
    "FIRSTPRIVATE" >> construct<OmpClause>(construct<OmpClause::Firstprivate>(
                          parenthesized(Parser<OmpObjectList>{}))) ||
    "FROM" >> construct<OmpClause>(construct<OmpClause::From>(
                  parenthesized(Parser<OmpFromClause>{}))) ||
    "FULL" >> construct<OmpClause>(construct<OmpClause::Full>()) ||
    "GRAINSIZE" >> construct<OmpClause>(construct<OmpClause::Grainsize>(
                       parenthesized(Parser<OmpGrainsizeClause>{}))) ||
    "GRAPH_ID" >> construct<OmpClause>(construct<OmpClause::GraphId>(
                      parenthesized(Parser<OmpGraphIdClause>{}))) ||
    "GRAPH_RESET" >>
        construct<OmpClause>(construct<OmpClause::GraphReset>(
            maybe(parenthesized(Parser<OmpGraphResetClause>{})))) ||
    "HAS_DEVICE_ADDR" >>
        construct<OmpClause>(construct<OmpClause::HasDeviceAddr>(
            parenthesized(Parser<OmpObjectList>{}))) ||
    "HINT" >> construct<OmpClause>(construct<OmpClause::Hint>(
                  parenthesized(Parser<OmpHintClause>{}))) ||
    "HOLDS" >> construct<OmpClause>(construct<OmpClause::Holds>(
                   parenthesized(Parser<OmpHoldsClause>{}))) ||
    "IF" >> construct<OmpClause>(construct<OmpClause::If>(
                parenthesized(Parser<OmpIfClause>{}))) ||
    "INBRANCH" >> construct<OmpClause>(construct<OmpClause::Inbranch>()) ||
    "INDIRECT" >> construct<OmpClause>(construct<OmpClause::Indirect>(
                      maybe(parenthesized(scalarLogicalExpr)))) ||
    "INIT"_id >> construct<OmpClause>(construct<OmpClause::Init>(
                     parenthesized(Parser<OmpInitClause>{}))) ||
    "INCLUSIVE" >> construct<OmpClause>(construct<OmpClause::Inclusive>(
                       parenthesized(Parser<OmpObjectList>{}))) ||
    "INITIALIZER" >> construct<OmpClause>(construct<OmpClause::Initializer>(
                         parenthesized(Parser<OmpInitializerClause>{}))) ||
    "IS_DEVICE_PTR" >> construct<OmpClause>(construct<OmpClause::IsDevicePtr>(
                           parenthesized(Parser<OmpObjectList>{}))) ||
    "LASTPRIVATE" >> construct<OmpClause>(construct<OmpClause::Lastprivate>(
                         parenthesized(Parser<OmpLastprivateClause>{}))) ||
    "LINEAR" >> construct<OmpClause>(construct<OmpClause::Linear>(
                    parenthesized(Parser<OmpLinearClause>{}))) ||
    "LINK" >> construct<OmpClause>(construct<OmpClause::Link>(
                  parenthesized(Parser<OmpObjectList>{}))) ||
    "LOOPRANGE" >> construct<OmpClause>(construct<OmpClause::Looprange>(
                       parenthesized(Parser<OmpLooprangeClause>{}))) ||
    "MAP" >> construct<OmpClause>(construct<OmpClause::Map>(
                 parenthesized(Parser<OmpMapClause>{}))) ||
    "MATCH" >> construct<OmpClause>(construct<OmpClause::Match>(
                   parenthesized(Parser<OmpMatchClause>{}))) ||
    "MERGEABLE" >> construct<OmpClause>(construct<OmpClause::Mergeable>()) ||
    "MESSAGE" >> construct<OmpClause>(construct<OmpClause::Message>(
                     parenthesized(Parser<OmpMessageClause>{}))) ||
    "NOCONTEXT" >> construct<OmpClause>(construct<OmpClause::Nocontext>(
                       parenthesized(scalarLogicalExpr))) ||
    "NOGROUP" >> construct<OmpClause>(construct<OmpClause::Nogroup>()) ||
    "NONTEMPORAL" >> construct<OmpClause>(construct<OmpClause::Nontemporal>(
                         parenthesized(Parser<OmpObjectList>{}))) ||
    "NOTINBRANCH" >>
        construct<OmpClause>(construct<OmpClause::Notinbranch>()) ||
    "NOVARIANTS" >> construct<OmpClause>(construct<OmpClause::Novariants>(
                        parenthesized(scalarLogicalExpr))) ||
    "NOWAIT" >> construct<OmpClause>(construct<OmpClause::Nowait>()) ||
    "NO_OPENMP"_id >> construct<OmpClause>(construct<OmpClause::NoOpenmp>(
                          maybe(parenthesized(Parser<OmpNoOpenMPClause>{})))) ||
    "NO_OPENMP_ROUTINES" >>
        construct<OmpClause>(construct<OmpClause::NoOpenmpRoutines>()) ||
    "NO_PARALLELISM" >>
        construct<OmpClause>(construct<OmpClause::NoParallelism>(
            maybe(parenthesized(scalarLogicalConstantExpr)))) ||
    "NUM_TASKS" >> construct<OmpClause>(construct<OmpClause::NumTasks>(
                       parenthesized(Parser<OmpNumTasksClause>{}))) ||
    "NUM_TEAMS" >> construct<OmpClause>(construct<OmpClause::NumTeams>(
                       parenthesized(Parser<OmpNumTeamsClause>{}))) ||
    "NUM_THREADS" >> construct<OmpClause>(construct<OmpClause::NumThreads>(
                         parenthesized(Parser<OmpNumThreadsClause>{}))) ||
    "OMPX_BARE" >> construct<OmpClause>(construct<OmpClause::OmpxBare>()) ||
    "ORDER" >> construct<OmpClause>(construct<OmpClause::Order>(
                   parenthesized(Parser<OmpOrderClause>{}))) ||
    "ORDERED" >> construct<OmpClause>(construct<OmpClause::Ordered>(
                     maybe(parenthesized(scalarIntConstantExpr)))) ||
    "OTHERWISE" >> construct<OmpClause>(construct<OmpClause::Otherwise>(
                       maybe(parenthesized(Parser<OmpOtherwiseClause>{})))) ||
    "PARTIAL" >> construct<OmpClause>(construct<OmpClause::Partial>(
                     maybe(parenthesized(scalarIntConstantExpr)))) ||
    "PRIORITY" >> construct<OmpClause>(construct<OmpClause::Priority>(
                      parenthesized(scalarIntExpr))) ||
    "PRIVATE" >> construct<OmpClause>(construct<OmpClause::Private>(
                     parenthesized(Parser<OmpObjectList>{}))) ||
    "PROC_BIND" >> construct<OmpClause>(construct<OmpClause::ProcBind>(
                       parenthesized(Parser<OmpProcBindClause>{}))) ||
    "REDUCTION"_id >> construct<OmpClause>(construct<OmpClause::Reduction>(
                          parenthesized(Parser<OmpReductionClause>{}))) ||
    "IN_REDUCTION" >> construct<OmpClause>(construct<OmpClause::InReduction>(
                          parenthesized(Parser<OmpInReductionClause>{}))) ||
    "DETACH" >> construct<OmpClause>(construct<OmpClause::Detach>(
                    parenthesized(Parser<OmpDetachClause>{}))) ||
    "TASK_REDUCTION" >>
        construct<OmpClause>(construct<OmpClause::TaskReduction>(
            parenthesized(Parser<OmpTaskReductionClause>{}))) ||
    "READ" >> construct<OmpClause>(construct<OmpClause::Read>()) ||
    "RELAXED" >> construct<OmpClause>(construct<OmpClause::Relaxed>()) ||
    "RELEASE" >> construct<OmpClause>(construct<OmpClause::Release>()) ||
    "REPLAYABLE" >> construct<OmpClause>(construct<OmpClause::Replayable>(
                        maybe(parenthesized(Parser<OmpReplayableClause>{})))) ||
    "REVERSE_OFFLOAD" >>
        construct<OmpClause>(construct<OmpClause::ReverseOffload>(
            maybe(parenthesized(scalarLogicalConstantExpr)))) ||
    "SAFELEN" >> construct<OmpClause>(construct<OmpClause::Safelen>(
                     parenthesized(scalarIntConstantExpr))) ||
    "SCHEDULE" >> construct<OmpClause>(construct<OmpClause::Schedule>(
                      parenthesized(Parser<OmpScheduleClause>{}))) ||
    "SEQ_CST" >> construct<OmpClause>(construct<OmpClause::SeqCst>()) ||
    "SELF_MAPS" >> construct<OmpClause>(construct<OmpClause::SelfMaps>(
                       maybe(parenthesized(scalarLogicalConstantExpr)))) ||
    "SEVERITY" >> construct<OmpClause>(construct<OmpClause::Severity>(
                      parenthesized(Parser<OmpSeverityClause>{}))) ||
    "SHARED" >> construct<OmpClause>(construct<OmpClause::Shared>(
                    parenthesized(Parser<OmpObjectList>{}))) ||
    "SIMD"_id >> construct<OmpClause>(construct<OmpClause::Simd>()) ||
    "SIMDLEN" >> construct<OmpClause>(construct<OmpClause::Simdlen>(
                     parenthesized(scalarIntConstantExpr))) ||
    "SIZES" >> construct<OmpClause>(construct<OmpClause::Sizes>(
                   parenthesized(nonemptyList(scalarIntExpr)))) ||
    "PERMUTATION" >> construct<OmpClause>(construct<OmpClause::Permutation>(
                         parenthesized(nonemptyList(scalarIntConstantExpr)))) ||
    "THREADS"_id >> construct<OmpClause>(construct<OmpClause::Threads>()) ||
    "THREADSET" >> construct<OmpClause>(construct<OmpClause::Threadset>(
                       parenthesized(Parser<OmpThreadsetClause>{}))) ||
    "THREAD_LIMIT" >> construct<OmpClause>(construct<OmpClause::ThreadLimit>(
                          parenthesized(Parser<OmpThreadLimitClause>{}))) ||
    "TO" >> construct<OmpClause>(construct<OmpClause::To>(
                parenthesized(Parser<OmpToClause>{}))) ||
    "TRANSPARENT" >>
        construct<OmpClause>(construct<OmpClause::Transparent>(
            maybe(parenthesized(Parser<OmpTransparentClause>{})))) ||
    "USE" >> construct<OmpClause>(construct<OmpClause::Use>(
                 parenthesized(Parser<OmpObject>{}))) ||
    "USE_DEVICE_PTR" >> construct<OmpClause>(construct<OmpClause::UseDevicePtr>(
                            parenthesized(Parser<OmpObjectList>{}))) ||
    "USE_DEVICE_ADDR" >>
        construct<OmpClause>(construct<OmpClause::UseDeviceAddr>(
            parenthesized(Parser<OmpObjectList>{}))) ||
    "USES_ALLOCATORS" >>
        construct<OmpClause>(construct<OmpClause::UsesAllocators>(
            parenthesized(Parser<OmpUsesAllocatorsClause>{}))) ||
    "UNIFIED_ADDRESS" >>
        construct<OmpClause>(construct<OmpClause::UnifiedAddress>(
            maybe(parenthesized(scalarLogicalConstantExpr)))) ||
    "UNIFIED_SHARED_MEMORY" >>
        construct<OmpClause>(construct<OmpClause::UnifiedSharedMemory>(
            maybe(parenthesized(scalarLogicalConstantExpr)))) ||
    "UNIFORM" >> construct<OmpClause>(construct<OmpClause::Uniform>(
                     parenthesized(nonemptyList(name)))) ||
    "UNTIED" >> construct<OmpClause>(construct<OmpClause::Untied>()) ||
    "UPDATE" >> (construct<OmpClause>(construct<OmpClause::UpdateDependObjects>(
                     Parser<OmpUpdateDependObjectsClause>{})) ||
                    construct<OmpClause>(construct<OmpClause::Update>())) ||
    "WEAK" >> construct<OmpClause>(construct<OmpClause::Weak>()) ||
    "WHEN" >> construct<OmpClause>(construct<OmpClause::When>(
                  parenthesized(Parser<OmpWhenClause>{}))) ||
    "WRITE" >> construct<OmpClause>(construct<OmpClause::Write>()) ||
    // Cancellable constructs
    construct<OmpClause>(construct<OmpClause::CancellationConstructType>(
        Parser<OmpCancellationConstructTypeClause>{})))

// If allowCommas is true:
//   [[,] OmpClause] ...
// otherwise
//   [OmpClause] ...
struct OmpClauseListParser {
  using resultType = OmpClauseList;

  constexpr OmpClauseListParser(bool allowCommas = true)
      : allowCommas_(allowCommas) {}

  std::optional<resultType> Parse(ParseState &state) const {
    if (allowCommas_) {
      auto &&p{many(maybe(","_tok) >> sourced(Parser<OmpClause>{}))};
      return sourced(construct<OmpClauseList>(std::move(p))).Parse(state);
    } else {
      auto &&p{many(sourced(Parser<OmpClause>{}))};
      return sourced(construct<OmpClauseList>(std::move(p))).Parse(state);
    }
  }

private:
  const bool allowCommas_;
};

// 2.1 (variable | /common-block/ | array-sections)
TYPE_PARSER(construct<OmpObjectList>(nonemptyList(Parser<OmpObject>{})))

// --- Parsers for directives and constructs --------------------------

static inline constexpr auto IsDirective(llvm::omp::Directive dir) {
  return [dir](const OmpDirectiveName &name) -> bool { return dir == name.v; };
}

static inline constexpr auto IsMemberOf(const llvm::omp::Directives &dirs) {
  return [&dirs](const OmpDirectiveName &name) -> bool {
    return dirs.test(name.v);
  };
}

constexpr auto validEPC{//
    predicated(executionPartConstruct, [](auto &epc) {
      return !Unwrap<OpenMPMisplacedEndDirective>(epc) &&
          !Unwrap<OpenMPMisplacedEndDirective>(epc);
    })};

constexpr auto validBlock{many(validEPC)};

TYPE_PARSER(sourced(construct<OmpDirectiveName>(OmpDirectiveNameParser{})))

OmpDirectiveSpecification static makeFlushFromOldSyntax(Verbatim &&text,
    std::optional<OmpClauseList> &&clauses,
    std::optional<OmpArgumentList> &&args,
    OmpDirectiveSpecification::Flags &&flags) {
  return OmpDirectiveSpecification{OmpDirectiveName(text), std::move(args),
      std::move(clauses), std::move(flags)};
}

auto OmpDirectiveSpecificationParser::Parse(ParseState &state) const
    -> std::optional<resultType> {
  // Force this old-syntax parser to fail for FLUSH followed by '('.
  // Otherwise it could succeed on the new syntax but have one of
  // lists absent in the parsed result.
  // E.g. for FLUSH(x) SEQ_CST it would find no clauses following
  // the directive name, parse the argument list "(x)" and stop.
  auto &&fp{//
      applyFunction<OmpDirectiveSpecification>(makeFlushFromOldSyntax,
          verbatim("FLUSH"_tok) / !lookAhead("("_tok),
          maybe(OmpClauseListParser(allowCommas_)),
          maybe(parenthesized(
              OmpArgumentListParser<llvm::omp::Directive::OMPD_flush>{})),
          pure(OmpDirectiveSpecification::Flags(
              {OmpDirectiveSpecification::Flag::DeprecatedSyntax})))};
  if (auto &&ods{attempt(sourced(fp)).Parse(state)}) {
    return std::move(ods);
  }

  // Parse DECLARE_VARIANT individually, because the "[base:]variant"
  // argument will conflict with DECLARE_REDUCTION's "ident:types...".
  auto &&dvp{//
      predicated(Parser<OmpDirectiveName>{},
          IsDirective(llvm::omp::Directive::OMPD_declare_variant)) >=
      sourced(construct<OmpDirectiveSpecification>(
          sourced(OmpDirectiveNameParser{}),
          maybe(parenthesized(OmpArgumentListParser<
              llvm::omp::Directive::OMPD_declare_variant>{})),
          maybe(OmpClauseListParser(allowCommas_)),
          pure(OmpDirectiveSpecification::Flags())))};
  if (auto &&ods{attempt(dvp).Parse(state)}) {
    return std::move(ods);
  }

  // Parse the standard syntax: directive [(arguments)] [clauses]
  auto &&odsp{//
      sourced(construct<OmpDirectiveSpecification>( //
          sourced(OmpDirectiveNameParser{}),
          maybe(parenthesized(OmpArgumentListParser<>{})),
          maybe(OmpClauseListParser(allowCommas_)),
          pure(OmpDirectiveSpecification::Flags())))};
  if (auto &&ods{attempt(odsp).Parse(state)}) {
    return std::move(ods);
  }

  return std::nullopt;
}

static bool IsStandaloneOrdered(const OmpDirectiveSpecification &spec) {
  // An ORDERED directive is standalone if it has DOACROSS or DEPEND clause.
  // The directive name parser will always use OMPD_ordered_standalone
  // for "ORDERED".
  return spec.DirId() == llvm::omp::Directive::OMPD_ordered_standalone &&
      llvm::any_of(spec.Clauses().v, [](const OmpClause &clause) {
        llvm::omp::Clause id{clause.Id()};
        return id == llvm::omp::Clause::OMPC_depend ||
            id == llvm::omp::Clause::OMPC_doacross;
      });
}

struct StrictlyStructuredBlockParser {
  using resultType = Block;

  std::optional<resultType> Parse(ParseState &state) const {
    // Detect BLOCK construct without parsing the entire thing.
    if (lookAhead(skipStuffBeforeStatement >> "BLOCK"_tok).Parse(state)) {
      if (auto &&epc{executionPartConstruct.Parse(state)}) {
        if (GetFortranBlockConstruct(*epc) != nullptr) {
          Block body;
          body.emplace_back(std::move(*epc));
          return std::move(body);
        }
      }
    }
    return std::nullopt;
  }
};

struct LooselyStructuredBlockParser {
  using resultType = Block;

  std::optional<resultType> Parse(ParseState &state) const {
    // Detect BLOCK construct without parsing the entire thing.
    if (lookAhead(skipStuffBeforeStatement >> "BLOCK"_tok).Parse(state)) {
      return std::nullopt;
    }
    if (auto &&body{validBlock.Parse(state)}) {
      // Empty body is ok.
      return std::move(body);
    }
    return std::nullopt;
  }
};

struct NonBlockDoConstructParser {
  using resultType = Block;

  std::optional<resultType> Parse(ParseState &state) const {
    std::set<Label> labels;
    Block body;

    // Parse nests like
    // do 20 i = 1, n     LabelDoStmt.t<Label> = 20
    //   do 10 j = 1, m
    //     ...
    //   10 continue      Statement<...>.label = 10
    // 20 continue

    // Keep parsing ExecutionPartConstructs until the set of open label-do
    // statements becomes empty, or until the EPC parser fails.
    auto processEpc{[&](ExecutionPartConstruct &&epc) {
      // The parsed epc may be a construct. In such case, get the final
      // label from it.
      if (auto &&label{GetStatementLabel(epc)}) {
        labels.erase(*label);
      } else if (auto *omp{Unwrap<OpenMPConstruct>(epc)}) {
        if (auto &&label{GetFinalLabel(*omp)}) {
          labels.erase(*label);
        }
      }
      if (auto *labelDo{Unwrap<LabelDoStmt>(epc)}) {
        labels.insert(std::get<Label>(labelDo->t));
      }
      body.push_back(std::move(epc));
    }};

    auto nonBlockDo{predicated(executionPartConstruct,
        [](auto &epc) { return Unwrap<LabelDoStmt>(epc); })};

    if (auto &&nbd{nonBlockDo.Parse(state)}) {
      processEpc(std::move(*nbd));
      while (auto &&epc{attempt(validEPC).Parse(state)}) {
        processEpc(std::move(*epc));
        if (labels.empty()) {
          break;
        }
      }
    }

    if (!body.empty()) {
      return std::move(body);
    }
    return std::nullopt;
  }
};

struct LoopNestParser {
  using resultType = Block;

  std::optional<resultType> Parse(ParseState &state) const {
    // Parse !$DIR as an ExecutionPartConstruct
    auto fortranDirective{predicated(executionPartConstruct,
        [](auto &epc) { return Unwrap<CompilerDirective>(epc); })};
    // Parse DO loop as an ExecutionPartConstruct
    auto fortranDoConstruct{predicated(executionPartConstruct,
        [&](auto &epc) { return Unwrap<DoConstruct>(epc); })};
    ParseState backtrack{state};

    Block body;
    llvm::move(*many(fortranDirective).Parse(state), std::back_inserter(body));

    if (auto &&doLoop{attempt(fortranDoConstruct).Parse(state)}) {
      body.push_back(std::move(*doLoop));
      return std::move(body);
    }
    if (auto &&labelDo{attempt(NonBlockDoConstructParser{}).Parse(state)}) {
      llvm::move(*labelDo, std::back_inserter(body));
      return std::move(body);
    }
    if (auto &&sblock{attempt(StrictlyStructuredBlockParser{}).Parse(state)}) {
      llvm::move(*sblock, std::back_inserter(body));
      return std::move(body);
    }
    // If it's neither a DO-loop, nor a BLOCK, undo the parsing of the
    // directives and fail.
    state = backtrack;
    return std::nullopt;
  }
};

TYPE_PARSER(construct<OmpErrorDirective>(
    predicated(Parser<OmpDirectiveName>{},
        IsDirective(llvm::omp::Directive::OMPD_error)) >=
    OmpDirectiveSpecificationParser{}))

TYPE_PARSER(construct<OmpNothingDirective>(
    predicated(Parser<OmpDirectiveName>{},
        IsDirective(llvm::omp::Directive::OMPD_nothing)) >=
    OmpDirectiveSpecificationParser{}))

TYPE_PARSER( //
    sourced(construct<OmpUtilityDirective>(Parser<OmpErrorDirective>{})) ||
    sourced(construct<OmpUtilityDirective>(Parser<OmpNothingDirective>{})))

TYPE_PARSER(construct<OmpMetadirectiveDirective>(
    predicated(Parser<OmpDirectiveName>{},
        IsDirective(llvm::omp::Directive::OMPD_metadirective)) >=
    OmpDirectiveSpecificationParser{}))

struct OmpDirectiveParser {
  using resultType = OmpDirectiveSpecification;

  constexpr OmpDirectiveParser(llvm::omp::Directives dirs) : dirs_(dirs) {}
  constexpr OmpDirectiveParser(llvm::omp::Directive dir) : dirs_({dir}) {}

  std::optional<resultType> Parse(ParseState &state) const {
    auto p{predicated(Parser<OmpDirectiveName>{}, IsMemberOf(dirs_)) >=
        OmpDirectiveSpecificationParser{}};
    return p.Parse(state);
  }

private:
  llvm::omp::Directives dirs_;
};

// Parse the directive that begins a construct. In some cases the directive
// has to be preceded with an explicit "BEGIN", in other cases the begin is
// assumed to be implicit. This parser is invoked after the OpenMP sentinel
// has been consumed.
// Note: Even if OMPD_begin_somename exists, the directive(s) to parse should
// use the non-begin id, i.e. OMPD_somename.
struct OmpBeginDirectiveParser {
  using resultType = OmpDirectiveSpecification;

  constexpr OmpBeginDirectiveParser(
      llvm::omp::Directives dirs, bool implicit = true)
      : dparser_(dirs), implicit_(implicit) {}
  constexpr OmpBeginDirectiveParser(
      llvm::omp::Directive dir, bool implicit = true)
      : dparser_(dir), implicit_(implicit) {}

  std::optional<resultType> Parse(ParseState &state) const {
    if (implicit_) {
      return dparser_.Parse(state);
    }

    if (auto &&beginToken{verbatim("BEGIN"_sptok).Parse(state)}) {
      if (auto &&dirSpec{dparser_.Parse(state)}) {
        // Extend the "source" on both the OmpDirectiveName and the
        // OmpDirectiveNameSpecification.
        CharBlock &nameSource{std::get<OmpDirectiveName>(dirSpec->t).source};
        nameSource.ExtendToCover(beginToken->source);
        dirSpec->source.ExtendToCover(beginToken->source);
        std::get<OmpDirectiveSpecification::Flags>(dirSpec->t)
            .set(OmpDirectiveSpecification::Flag::ExplicitBegin);
        return std::move(*dirSpec);
      }
    }
    return std::nullopt;
  }

private:
  OmpDirectiveParser dparser_;
  bool implicit_;
};

// Parse the directive that end a construct. In all cases the directive
// must be preceded with an explicit "END". This parser is invoked directly
// from other construct parsers, so it must handle the OpenMP sentinel.
// Note: Even if OMPD_end_somename exists, the directive(s) to parse should
// use the non-end id, i.e. OMPD_somename.
struct OmpEndDirectiveParser {
  using resultType = OmpDirectiveSpecification;

  constexpr OmpEndDirectiveParser(llvm::omp::Directives dirs)
      : dparser_(dirs) {}
  constexpr OmpEndDirectiveParser(llvm::omp::Directive dir) : dparser_(dir) {}

  std::optional<resultType> Parse(ParseState &state) const {
    if (startOmpLine.Parse(state)) {
      if (auto endToken{verbatim("END"_sptok).Parse(state)}) {
        if (auto &&spec{dparser_.Parse(state)}) {
          // Extend the "source" on both the OmpDirectiveName and the
          // OmpDirectiveNameSpecification.
          CharBlock &nameSource{std::get<OmpDirectiveName>(spec->t).source};
          nameSource.ExtendToCover(endToken->source);
          spec->source.ExtendToCover(endToken->source);
          return std::move(*spec);
        }
      }
    }
    return std::nullopt;
  }

private:
  OmpDirectiveParser dparser_;
};

struct OmpStatementConstructParser {
  using resultType = OmpBlockConstruct;

  constexpr OmpStatementConstructParser(
      llvm::omp::Directive dir, bool implicit = true)
      : dir_(dir), implicit_(implicit) {}

  std::optional<resultType> Parse(ParseState &state) const {
    if (auto begin{OmpBeginDirectiveParser(dir_, implicit_).Parse(state)}) {
      Block body;
      if (auto stmt{attempt(validEPC).Parse(state)}) {
        body.emplace_back(std::move(*stmt));
      }
      // Allow empty block. Check for this in semantics.

      auto end{maybe(OmpEndDirectiveParser{dir_}).Parse(state)};
      return OmpBlockConstruct{OmpBeginDirective(std::move(*begin)),
          std::move(body),
          llvm::transformOptional(std::move(*end),
              [](auto &&s) { return OmpEndDirective(std::move(s)); })};
    }
    return std::nullopt;
  }

private:
  llvm::omp::Directive dir_;
  bool implicit_;
};

struct OmpBlockConstructParser {
  using resultType = OmpBlockConstruct;

  constexpr OmpBlockConstructParser(
      llvm::omp::Directive dir, bool implicit = true)
      : dir_(dir), implicit_(implicit) {}

  std::optional<resultType> Parse(ParseState &state) const {
    if (auto &&begin{OmpBeginDirectiveParser(dir_, implicit_).Parse(state)}) {
      if (IsStandaloneOrdered(*begin)) {
        return std::nullopt;
      }
      if (auto &&body{attempt(StrictlyStructuredBlockParser{}).Parse(state)}) {
        // Try strictly-structured block with an optional end-directive
        auto end{maybe(OmpEndDirectiveParser{dir_}).Parse(state)};
        SwitchToBlockOrdered(*begin, *end);
        return OmpBlockConstruct{OmpBeginDirective(std::move(*begin)),
            std::move(*body),
            llvm::transformOptional(std::move(*end),
                [](auto &&s) { return OmpEndDirective(std::move(s)); })};
      } else if (auto &&body{
                     attempt(LooselyStructuredBlockParser{}).Parse(state)}) {
        // Try loosely-structured block with a mandatory end-directive.
        auto end{maybe(OmpEndDirectiveParser{dir_}).Parse(state)};
        // Delay the error for a missing end-directive until semantics so that
        // we have better control over the output.
        SwitchToBlockOrdered(*begin, *end);
        return OmpBlockConstruct{OmpBeginDirective(std::move(*begin)),
            std::move(*body),
            llvm::transformOptional(std::move(*end),
                [](auto &&s) { return OmpEndDirective(std::move(s)); })};
      }
    }
    return std::nullopt;
  }

private:
  // There are two directive ids corresponding to "ORDERED", and the
  // directive name parser will always use OMPD_ordered_standalone.
  // Change it to OMPD_ordered_blockassoc once we've confirmed that
  // this is the block-associated variant.
  void SwitchToBlockOrdered(const OmpDirectiveSpecification &begin,
      const std::optional<OmpDirectiveSpecification> &end) const {
    if (begin.DirId() == llvm::omp::Directive::OMPD_ordered_standalone) {
      const_cast<OmpDirectiveName &>(begin.DirName()).v =
          llvm::omp::Directive::OMPD_ordered_blockassoc;
      if (end) {
        const_cast<OmpDirectiveName &>(end->DirName()).v =
            llvm::omp::Directive::OMPD_ordered_blockassoc;
      }
    }
  }

  llvm::omp::Directive dir_;
  bool implicit_;
};

struct OmpLoopConstructParser {
  using resultType = OpenMPLoopConstruct;

  constexpr OmpLoopConstructParser(
      llvm::omp::Directives dirs, bool implicit = true)
      : dirs_(dirs), implicit_(implicit) {}

  std::optional<resultType> Parse(ParseState &state) const {
    auto ompLoopConstruct{asBlock(predicated(executionPartConstruct,
        [](auto &epc) { return Unwrap<OpenMPLoopConstruct>(epc); }))};
    auto loopItem{LoopNestParser{} || ompLoopConstruct};

    if (auto &&begin{OmpBeginDirectiveParser(dirs_, implicit_).Parse(state)}) {
      auto loopDir{begin->DirId()};
      auto assoc{llvm::omp::getDirectiveAssociation(loopDir)};
      if (assoc == llvm::omp::Association::LoopNest) {
        if (auto &&item{attempt(loopItem).Parse(state)}) {
          auto end{maybe(OmpEndDirectiveParser{loopDir}).Parse(state)};
          return OpenMPLoopConstruct{OmpBeginDirective(std::move(*begin)),
              std::move(*item),
              llvm::transformOptional(std::move(*end),
                  [](auto &&s) { return OmpEndDirective(std::move(s)); })};
        } else if (auto &&empty{pure<Block>().Parse(state)}) {
          // Allow empty body.
          auto end{maybe(OmpEndDirectiveParser{loopDir}).Parse(state)};
          return OpenMPLoopConstruct{OmpBeginDirective(std::move(*begin)),
              std::move(*empty),
              llvm::transformOptional(std::move(*end),
                  [](auto &&s) { return OmpEndDirective(std::move(s)); })};
        }
      } else if (assoc == llvm::omp::Association::LoopSequence) {
        // Parse loop sequence as a block.
        if (auto &&body{validBlock.Parse(state)}) {
          auto end{maybe(OmpEndDirectiveParser{loopDir}).Parse(state)};
          return OpenMPLoopConstruct{OmpBeginDirective(std::move(*begin)),
              std::move(*body),
              llvm::transformOptional(std::move(*end),
                  [](auto &&s) { return OmpEndDirective(std::move(s)); })};
        }
      } else {
        llvm_unreachable("Unexpected association");
      }
    }
    return std::nullopt;
  }

private:
  llvm::omp::Directives dirs_;
  bool implicit_;
};

struct OmpDeclarativeAllocateParser {
  using resultType = OmpAllocateDirective;

  std::optional<resultType> Parse(ParseState &state) const {
    constexpr llvm::omp::Directive dir{llvm::omp::Directive::OMPD_allocate};
    if (auto &&begin{attempt(OmpBeginDirectiveParser(dir)).Parse(state)}) {
      Block empty;
      auto end{maybe(OmpEndDirectiveParser{dir}).Parse(state)};
      return OmpAllocateDirective{std::move(*begin), std::move(empty),
          llvm::transformOptional(std::move(*end),
              [](auto &&s) { return OmpEndDirective(std::move(s)); })};
    }
    return std::nullopt;
  }
};

struct OmpExecutableAllocateParser {
  using resultType = OmpAllocateDirective;

  std::optional<resultType> Parse(ParseState &state) const {
    OmpStatementConstructParser p{llvm::omp::Directive::OMPD_allocate};
    return construct<OmpAllocateDirective>(p).Parse(state);
  }
};

TYPE_PARSER(sourced(construct<OpenMPAllocatorsConstruct>(
    OmpStatementConstructParser{llvm::omp::Directive::OMPD_allocators})))

TYPE_PARSER(sourced(construct<OpenMPDispatchConstruct>(
    OmpStatementConstructParser{llvm::omp::Directive::OMPD_dispatch})))

// Parser for an arbitrary OpenMP ATOMIC construct.
//
// Depending on circumstances, an ATOMIC construct applies to one or more
// following statements. In certain cases when a single statement is
// expected, the end-directive is optional. The specifics depend on both
// the clauses used, and the form of the executable statement. To emit
// more meaningful messages in case of errors, the exact analysis of the
// structure of the construct will be delayed until semantic checks.
//
// The parser will first try the case when the end-directive is present,
// and will parse at most "BodyLimit" (and potentially zero) constructs
// while looking for the end-directive before it gives up.
// Then it will assume that no end-directive is present, and will try to
// parse a single executable construct as the body of the construct.
//
// The limit on the number of constructs is there to reduce the amount of
// unnecessary parsing when the end-directive is absent. It's higher than
// the maximum number of statements in any valid construct to accept cases
// when extra statements are present by mistake.
// A problem can occur when atomic constructs without end-directive follow
// each other closely, e.g.
//   !$omp atomic write
//     x = v
//   !$omp atomic update
//     x = x + 1
//   ...
// The speculative parsing will become "recursive", and has the potential
// to take a (practically) infinite amount of time given a sufficiently
// large number of such constructs in a row. Since atomic constructs cannot
// contain other OpenMP constructs, guarding against recursive calls to the
// atomic construct parser solves the problem.
struct OmpAtomicConstructParser {
  using resultType = OpenMPAtomicConstruct;

  static constexpr size_t BodyLimit{5};

  std::optional<resultType> Parse(ParseState &state) const {
    if (recursing_) {
      return std::nullopt;
    }
    recursing_ = true;

    auto spec{OmpDirectiveSpecificationParser{}.Parse(state)};
    if (!spec || spec->DirId() != llvm::omp::Directive::OMPD_atomic) {
      recursing_ = false;
      return std::nullopt;
    }

    TailType tail;

    if (ParseOne(tail, state)) {
      if (!tail.first.empty()) {
        if (auto &&rest{attempt(LimitedTailParser(BodyLimit)).Parse(state)}) {
          for (auto &&s : rest->first) {
            tail.first.emplace_back(std::move(s));
          }
          assert(!tail.second);
          tail.second = std::move(rest->second);
        }
      }
      recursing_ = false;
      return OpenMPAtomicConstruct{OmpBeginDirective(std::move(*spec)),
          std::move(tail.first),
          llvm::transformOptional(std::move(tail.second),
              [](auto &&s) { return OmpEndDirective(std::move(s)); })};
    }

    recursing_ = false;
    return std::nullopt;
  }

private:
  // Begin-directive + TailType = entire construct.
  using TailType = std::pair<Block, std::optional<OmpDirectiveSpecification>>;

  // Parse either an ExecutionPartConstruct, or atomic end-directive. When
  // successful, record the result in the "tail" provided, otherwise fail.
  static std::optional<Success> ParseOne(TailType &tail, ParseState &state) {
    auto isUsable{[](const std::optional<ExecutionPartConstruct> &e) {
      return e && !std::holds_alternative<ErrorRecovery>(e->u);
    }};
    auto end{OmpEndDirectiveParser{llvm::omp::Directive::OMPD_atomic}};
    if (auto &&stmt{attempt(validEPC).Parse(state)}; isUsable(stmt)) {
      tail.first.emplace_back(std::move(*stmt));
    } else if (auto &&dir{attempt(end).Parse(state)}) {
      tail.second = std::move(*dir);
    } else {
      return std::nullopt;
    }
    return Success{};
  }

  struct LimitedTailParser {
    using resultType = TailType;

    constexpr LimitedTailParser(size_t count) : count_(count) {}

    std::optional<resultType> Parse(ParseState &state) const {
      TailType tail;

      for (size_t i{0}; i != count_; ++i) {
        if (ParseOne(tail, state)) {
          if (tail.second) {
            // Return when the end-directive was parsed.
            return std::move(tail);
          }
        } else {
          break;
        }
      }
      return std::nullopt;
    }

  private:
    const size_t count_;
  };

  // The recursion guard should become thread_local if parsing is ever
  // parallelized.
  static bool recursing_;
};

bool OmpAtomicConstructParser::recursing_{false};

TYPE_PARSER(sourced( //
    construct<OpenMPAtomicConstruct>(OmpAtomicConstructParser{})))

static bool IsSimpleStandalone(const OmpDirectiveName &name) {
  switch (name.v) {
  case llvm::omp::Directive::OMPD_barrier:
  case llvm::omp::Directive::OMPD_scan:
  case llvm::omp::Directive::OMPD_target_enter_data:
  case llvm::omp::Directive::OMPD_target_exit_data:
  case llvm::omp::Directive::OMPD_target_update:
  case llvm::omp::Directive::OMPD_taskwait:
  case llvm::omp::Directive::OMPD_taskyield:
    return true;
  default:
    return false;
  }
}

TYPE_PARSER(sourced( //
    construct<OpenMPSimpleStandaloneConstruct>(
        predicated(OmpDirectiveNameParser{}, IsSimpleStandalone) >=
        OmpDirectiveSpecificationParser{}) ||
    construct<OpenMPSimpleStandaloneConstruct>(
        predicated(OmpDirectiveSpecificationParser{}, IsStandaloneOrdered))))

TYPE_PARSER(sourced( //
    construct<OpenMPFlushConstruct>(
        predicated(OmpDirectiveNameParser{},
            IsDirective(llvm::omp::Directive::OMPD_flush)) >=
        OmpDirectiveSpecificationParser{})))

// 2.14.2 Cancellation Point construct
TYPE_PARSER(sourced( //
    construct<OpenMPCancellationPointConstruct>(
        predicated(OmpDirectiveNameParser{},
            IsDirective(llvm::omp::Directive::OMPD_cancellation_point)) >=
        OmpDirectiveSpecificationParser{})))

// 2.14.1 Cancel construct
TYPE_PARSER(sourced( //
    construct<OpenMPCancelConstruct>(
        predicated(OmpDirectiveNameParser{},
            IsDirective(llvm::omp::Directive::OMPD_cancel)) >=
        OmpDirectiveSpecificationParser{})))

TYPE_PARSER(sourced( //
    construct<OpenMPDepobjConstruct>(
        predicated(OmpDirectiveNameParser{},
            IsDirective(llvm::omp::Directive::OMPD_depobj)) >=
        OmpDirectiveSpecificationParser{})))

// OMP 5.2 14.1 Interop construct
TYPE_PARSER(sourced( //
    construct<OpenMPInteropConstruct>(
        predicated(OmpDirectiveNameParser{},
            IsDirective(llvm::omp::Directive::OMPD_interop)) >=
        OmpDirectiveSpecificationParser{})))

// Standalone Constructs
TYPE_PARSER(
    sourced( //
        construct<OpenMPStandaloneConstruct>(
            Parser<OpenMPSimpleStandaloneConstruct>{}) ||
        construct<OpenMPStandaloneConstruct>(Parser<OpenMPFlushConstruct>{}) ||
        // Try CANCELLATION POINT before CANCEL.
        construct<OpenMPStandaloneConstruct>(
            Parser<OpenMPCancellationPointConstruct>{}) ||
        construct<OpenMPStandaloneConstruct>(Parser<OpenMPCancelConstruct>{}) ||
        construct<OpenMPStandaloneConstruct>(
            Parser<OmpMetadirectiveDirective>{}) ||
        construct<OpenMPStandaloneConstruct>(Parser<OpenMPDepobjConstruct>{}) ||
        construct<OpenMPStandaloneConstruct>(
            Parser<OpenMPInteropConstruct>{})) /
    endOfLine)

TYPE_PARSER(construct<OmpInitializerClause>(Parser<OmpInitializerExpression>{}))

// OpenMP 5.2: 7.5.4 Declare Variant directive
TYPE_PARSER(sourced(construct<OmpDeclareVariantDirective>(
    predicated(Parser<OmpDirectiveName>{},
        IsDirective(llvm::omp::Directive::OMPD_declare_variant)) >=
    OmpDirectiveSpecificationParser{})))

// 2.16 Declare Reduction Construct
TYPE_PARSER(sourced(construct<OmpDeclareReductionDirective>(
    predicated(Parser<OmpDirectiveName>{},
        IsDirective(llvm::omp::Directive::OMPD_declare_reduction)) >=
    OmpStylizedInstanceCreator(OmpDirectiveSpecificationParser{}))))

// 2.10.6 Declare Target Construct
TYPE_PARSER(sourced(construct<OmpDeclareTargetDirective>(
    predicated(Parser<OmpDirectiveName>{},
        IsDirective(llvm::omp::Directive::OMPD_declare_target)) >=
    OmpDirectiveSpecificationParser{})))

static OmpMapperSpecifier ConstructOmpMapperSpecifier(
    std::optional<Name> &&mapperName, TypeSpec &&typeSpec, Name &&varName) {
  // If a name is present, parse: name ":" typeSpec "::" name
  // This matches the syntax: <mapper-name> : <type-spec> :: <variable-name>
  if (mapperName.has_value() && mapperName->ToString() != "default") {
    return OmpMapperSpecifier{
        mapperName->ToString(), std::move(typeSpec), std::move(varName)};
  }
  // If the name is missing, use the DerivedTypeSpec name to construct the
  // default mapper name.
  // This matches the syntax: <type-spec> :: <variable-name>
  if (DerivedTypeSpec * derived{std::get_if<DerivedTypeSpec>(&typeSpec.u)}) {
    return OmpMapperSpecifier{
        std::get<Name>(derived->t).ToString() + llvm::omp::OmpDefaultMapperName,
        std::move(typeSpec), std::move(varName)};
  }
  return OmpMapperSpecifier{std::string(llvm::omp::OmpDefaultMapperName),
      std::move(typeSpec), std::move(varName)};
}

// mapper-specifier
TYPE_PARSER(applyFunction<OmpMapperSpecifier>(ConstructOmpMapperSpecifier,
    maybe(name / ":" / !":"_tok), typeSpec / "::", name))

// OpenMP 5.2: 5.8.8 Declare Mapper Construct
TYPE_PARSER(sourced(construct<OmpDeclareMapperDirective>(
    predicated(Parser<OmpDirectiveName>{},
        IsDirective(llvm::omp::Directive::OMPD_declare_mapper)) >=
    OmpDirectiveSpecificationParser{})))

TYPE_PARSER(construct<OmpCombinerExpression>(OmpStylizedExpressionParser{}))
TYPE_PARSER(construct<OmpInitializerExpression>(OmpStylizedExpressionParser{}))

TYPE_PARSER(sourced(construct<OpenMPCriticalConstruct>(
    OmpBlockConstructParser{llvm::omp::Directive::OMPD_critical})))

// 2.8.2 Declare Simd construct
TYPE_PARSER(sourced(construct<OmpDeclareSimdDirective>(
    predicated(Parser<OmpDirectiveName>{},
        IsDirective(llvm::omp::Directive::OMPD_declare_simd)) >=
    OmpDirectiveSpecificationParser{})))

TYPE_PARSER(sourced( //
    construct<OmpGroupprivateDirective>(
        predicated(OmpDirectiveNameParser{},
            IsDirective(llvm::omp::Directive::OMPD_groupprivate)) >=
        OmpDirectiveSpecificationParser{})))

// 2.4 Requires construct
TYPE_PARSER(sourced(construct<OmpRequiresDirective>(
    predicated(OmpDirectiveNameParser{},
        IsDirective(llvm::omp::Directive::OMPD_requires)) >=
    OmpDirectiveSpecificationParser{})))

// 2.15.2 Threadprivate directive
TYPE_PARSER(sourced( //
    construct<OmpThreadprivateDirective>(
        predicated(OmpDirectiveNameParser{},
            IsDirective(llvm::omp::Directive::OMPD_threadprivate)) >=
        OmpDirectiveSpecificationParser{})))

// Assumes Construct
TYPE_PARSER(sourced(construct<OmpAssumesDirective>(
    predicated(OmpDirectiveNameParser{},
        IsDirective(llvm::omp::Directive::OMPD_assumes)) >=
    OmpDirectiveSpecificationParser{})))

// Declarative constructs
TYPE_PARSER(
    startOmpLine >> withMessage("expected OpenMP construct"_err_en_US,
                        sourced(construct<OpenMPDeclarativeConstruct>(
                                    Parser<OmpAssumesDirective>{}) ||
                            construct<OpenMPDeclarativeConstruct>(
                                Parser<OmpDeclareReductionDirective>{}) ||
                            construct<OpenMPDeclarativeConstruct>(
                                Parser<OmpDeclareMapperDirective>{}) ||
                            construct<OpenMPDeclarativeConstruct>(
                                Parser<OmpDeclareSimdDirective>{}) ||
                            construct<OpenMPDeclarativeConstruct>(
                                Parser<OmpDeclareTargetDirective>{}) ||
                            construct<OpenMPDeclarativeConstruct>(
                                Parser<OmpDeclareVariantDirective>{}) ||
                            construct<OpenMPDeclarativeConstruct>(
                                sourced(OmpDeclarativeAllocateParser{})) ||
                            construct<OpenMPDeclarativeConstruct>(
                                Parser<OmpGroupprivateDirective>{}) ||
                            construct<OpenMPDeclarativeConstruct>(
                                Parser<OmpRequiresDirective>{}) ||
                            construct<OpenMPDeclarativeConstruct>(
                                Parser<OmpThreadprivateDirective>{}) ||
                            construct<OpenMPDeclarativeConstruct>(
                                Parser<OmpUtilityDirective>{}) ||
                            construct<OpenMPDeclarativeConstruct>(
                                Parser<OmpMetadirectiveDirective>{})) /
                            endOmpLine))

TYPE_PARSER(sourced(construct<OmpAssumeDirective>(
    OmpBlockConstructParser{llvm::omp::Directive::OMPD_assume})))

// Block Construct
#define MakeBlockConstruct(dir) \
  sourced(construct<OmpBlockConstruct>(OmpBlockConstructParser{dir}))
TYPE_PARSER( //
    MakeBlockConstruct(llvm::omp::Directive::OMPD_masked) ||
    MakeBlockConstruct(llvm::omp::Directive::OMPD_master) ||
    MakeBlockConstruct(llvm::omp::Directive::OMPD_ordered_standalone) ||
    MakeBlockConstruct(llvm::omp::Directive::OMPD_parallel_masked) ||
    MakeBlockConstruct(llvm::omp::Directive::OMPD_parallel_master) ||
    MakeBlockConstruct(llvm::omp::Directive::OMPD_parallel_workshare) ||
    MakeBlockConstruct(llvm::omp::Directive::OMPD_parallel) ||
    MakeBlockConstruct(llvm::omp::Directive::OMPD_scope) ||
    MakeBlockConstruct(llvm::omp::Directive::OMPD_single) ||
    MakeBlockConstruct(llvm::omp::Directive::OMPD_target_data) ||
    MakeBlockConstruct(llvm::omp::Directive::OMPD_target_parallel) ||
    MakeBlockConstruct(llvm::omp::Directive::OMPD_target_teams) ||
    MakeBlockConstruct(
        llvm::omp::Directive::OMPD_target_teams_workdistribute) ||
    MakeBlockConstruct(llvm::omp::Directive::OMPD_target) ||
    MakeBlockConstruct(llvm::omp::Directive::OMPD_task) ||
    MakeBlockConstruct(llvm::omp::Directive::OMPD_taskgraph) ||
    MakeBlockConstruct(llvm::omp::Directive::OMPD_taskgroup) ||
    MakeBlockConstruct(llvm::omp::Directive::OMPD_teams) ||
    MakeBlockConstruct(llvm::omp::Directive::OMPD_teams_workdistribute) ||
    MakeBlockConstruct(llvm::omp::Directive::OMPD_workshare) ||
    MakeBlockConstruct(llvm::omp::Directive::OMPD_workdistribute))
#undef MakeBlockConstruct

TYPE_PARSER(sourced(
    construct<OmpDelimitedMetadirectiveDirective>(OmpBlockConstructParser{
        llvm::omp::Directive::OMPD_metadirective, /*implicit=*/false})))

// OMP SECTIONS Directive
static constexpr llvm::omp::Directives GetSectionsDirectives() {
  constexpr llvm::omp::Directives sectionsDirectives{
      llvm::omp::Directive::OMPD_sections,
      llvm::omp::Directive::OMPD_parallel_sections,
  };
  return sectionsDirectives;
}

// OMP BEGIN and END SECTIONS Directive
TYPE_PARSER(construct<OmpBeginSectionsDirective>(
    OmpBeginDirectiveParser(GetSectionsDirectives())))

TYPE_PARSER(construct<OmpEndSectionsDirective>(
    OmpEndDirectiveParser(GetSectionsDirectives())))

static constexpr auto sectionDir{
    startOmpLine >> (predicated(OmpDirectiveNameParser{},
                         IsDirective(llvm::omp::Directive::OMPD_section)) >=
                        OmpDirectiveSpecificationParser{})};

// OMP SECTIONS (OpenMP 5.0 - 2.8.1), PARALLEL SECTIONS (OpenMP 5.0 - 2.13.3)
TYPE_PARSER(sourced(construct<OpenMPSectionsConstruct>(
    Parser<OmpBeginSectionsDirective>{} / endOmpLine,
    cons( //
        construct<OpenMPConstruct>(sourced(
            construct<OmpSectionDirective>(maybe(sectionDir), validBlock))),
        many(construct<OpenMPConstruct>(
            sourced(construct<OmpSectionDirective>(sectionDir, validBlock))))),
    maybe(Parser<OmpEndSectionsDirective>{} / endOmpLine))))

static bool IsExecutionPart(const OmpDirectiveName &name) {
  return name.IsExecutionPart();
}

TYPE_PARSER(construct<OpenMPExecDirective>(startOmpLine >>
    first( //
        predicated(Parser<OmpDirectiveName>{}, IsExecutionPart),
        // begin/end metadirective
        predicated("BEGIN"_sptok >> Parser<OmpDirectiveName>{},
            IsDirective(llvm::omp::Directive::OMPD_metadirective)))))

TYPE_CONTEXT_PARSER("OpenMP construct"_en_US,
    startOmpLine >>
        withMessage("expected OpenMP construct"_err_en_US,
            first(construct<OpenMPConstruct>(Parser<OpenMPSectionsConstruct>{}),
                construct<OpenMPConstruct>(Parser<OpenMPLoopConstruct>{}),
                construct<OpenMPConstruct>(
                    sourced(OmpExecutableAllocateParser{})),
                construct<OpenMPConstruct>(Parser<OmpBlockConstruct>{}),
                // OmpBlockConstruct is attempted before
                // OpenMPStandaloneConstruct to resolve !$OMP ORDERED
                construct<OpenMPConstruct>(Parser<OpenMPStandaloneConstruct>{}),
                construct<OpenMPConstruct>(Parser<OpenMPAtomicConstruct>{}),
                construct<OpenMPConstruct>(Parser<OmpUtilityDirective>{}),
                construct<OpenMPConstruct>(Parser<OpenMPDispatchConstruct>{}),
                construct<OpenMPConstruct>(Parser<OpenMPAllocatorsConstruct>{}),
                construct<OpenMPConstruct>(Parser<OmpAssumeDirective>{}),
                construct<OpenMPConstruct>(Parser<OpenMPCriticalConstruct>{}),
                construct<OpenMPConstruct>(
                    Parser<OmpDelimitedMetadirectiveDirective>{}))))

static constexpr llvm::omp::Directives GetLoopDirectives() {
  using SourceLanguage = llvm::omp::SourceLanguage;
  llvm::omp::Directives loopDirectives;

  for (auto dirId : llvm::omp::directives()) {
    auto assoc{getDirectiveAssociation(dirId)};
    if (assoc == llvm::omp::Association::LoopNest ||
        assoc == llvm::omp::Association::LoopSequence) {
      auto langs{getDirectiveLanguages(dirId)};
      if (llvm::to_underlying(langs & SourceLanguage::Fortran) != 0) {
        loopDirectives.set(dirId);
      }
    }
  }
  return loopDirectives;
}

TYPE_PARSER(sourced(construct<OpenMPLoopConstruct>(
    OmpLoopConstructParser(GetLoopDirectives()))))

static constexpr llvm::omp::Directives GetAllDirectives() {
  return ~llvm::omp::Directives();
}

TYPE_PARSER(construct<OpenMPMisplacedEndDirective>(
    OmpEndDirectiveParser{GetAllDirectives()}))

// A string following an OpenMP sentinel that is not a recognized directive.
// When it follows an implementation-defined extension sentinel (!$omx / !$ompx)
// the node is flagged (true) so that semantics ignores it with a warning rather
// than reporting an error, allowing portable use of vendor extensions
// (OpenMP 5.2, section 3.1).
//
// This is a fallback that is attempted before the enclosing program unit is
// reparsed as an execution-part construct, so the standard "!$omp" branch uses
// the strict "_id" spelling: it must not prefix-match the "!$omp" that begins
// "!$ompx" line, otherwise a valid extension directive such as "!$ompx barrier"
// would be misreported as an invalid "!$omp" directive instead of being handled
// as a real construct.
static constexpr auto skipUnrecognized{
    maybe("BEGIN"_sptok) >> !OmpDirectiveNameParser{} >> SkipTo<'\n'>{}};

static constexpr auto unrecognizedExtension{ompxSentinel >>
    construct<OpenMPInvalidDirective>(skipUnrecognized >> pure(true))};
static constexpr auto invalidDirective{"!$OMP"_id >>
    construct<OpenMPInvalidDirective>(skipUnrecognized >> pure(false))};

TYPE_PARSER(sourced(
    skipStuffBeforeStatement >> (unrecognizedExtension || invalidDirective)))
} // namespace Fortran::parser
