//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "PanickingCallCheck.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/ExprCXX.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"

using namespace clang::ast_matchers;

namespace clang::tidy::safecxx {

namespace {

using Entry = PanickingCallCheck::Entry;

struct NamedEntry {
  StringRef Name;
  Entry E;
};

constexpr StringRef Bounds = "if the position is out of bounds";
constexpr StringRef Empty = "if the container is empty";
constexpr StringRef NoKey = "if the key is absent";
constexpr StringRef NoValue = "if there is no value";
constexpr StringRef BadText =
    "if the position is out of range or inside a character";
constexpr StringRef Overflow = "if the result is out of range";
constexpr StringRef Borrowed = "if the value is already borrowed";
constexpr StringRef Lengths = "if the lengths differ";

// The std2 functions that can panic. A member is listed under the name of
// its class template; a constructor under the name of the class twice.
const NamedEntry Table[] = {
    // vector
    {"vector::operator[]", {Bounds, false, "get' or 'get_mut"}},
    {"vector::front", {Empty, false, "first' or 'first_mut"}},
    {"vector::back", {Empty, false, "last' or 'last_mut"}},
    {"vector::insert", {Bounds, true, "try_insert"}},
    {"vector::insert_range", {Bounds, true, "try_insert_range"}},
    {"vector::remove", {Bounds, false, "try_remove"}},
    {"vector::swap_remove", {Bounds, false, "try_swap_remove"}},
    {"vector::swap", {Bounds, false, "try_swap"}},
    {"vector::erase", {Bounds, false, "try_erase"}},
    {"vector::split_off", {Bounds, true, "try_split_off"}},
    {"vector::push_back", {"", true, "try_push_back"}},
    {"vector::append", {"", true, "try_append"}},
    {"vector::append_range", {"", true, "try_append_range"}},
    {"vector::extend", {"", true, "try_extend"}},
    {"vector::resize", {"", true, "try_resize"}},
    {"vector::reserve", {"", true, "try_reserve"}},
    {"vector::shrink_to_fit", {"", true, "try_shrink_to_fit"}},
    {"vector::with_capacity", {"", true, "try_with_capacity"}},
    {"vector::vector", {"", true, "try_clone"}},
    // deque
    {"deque::operator[]", {Bounds, false, "get' or 'get_mut"}},
    {"deque::front", {Empty, false, "first' or 'first_mut"}},
    {"deque::back", {Empty, false, "last' or 'last_mut"}},
    {"deque::insert", {Bounds, true, "try_insert"}},
    {"deque::remove", {Bounds, false, "try_remove"}},
    {"deque::swap", {Bounds, false, "try_swap"}},
    {"deque::push_back", {"", true, "try_push_back"}},
    {"deque::push_front", {"", true, "try_push_front"}},
    {"deque::resize", {"", true, "try_resize"}},
    {"deque::reserve", {"", true, "try_reserve"}},
    {"deque::shrink_to_fit", {"", true, "try_shrink_to_fit"}},
    {"deque::deque", {"", true, "try_clone"}},
    // The adaptors
    {"stack::top", {Empty, false, "peek' or 'peek_mut"}},
    {"stack::push", {"", true, "try_push"}},
    {"stack::stack", {"", true, "try_clone"}},
    {"queue::front", {Empty, false, "peek"}},
    {"queue::back", {Empty, false, "peek_back"}},
    {"queue::push", {"", true, "try_push"}},
    {"queue::queue", {"", true, "try_clone"}},
    {"priority_queue::top", {Empty, false, "peek"}},
    {"priority_queue::push", {"", true, "try_push"}},
    // Strings
    {"basic_string_view::substr", {BadText, false, "checked_substr"}},
    {"basic_string_view::remove_prefix", {BadText, false, ""}},
    {"basic_string_view::remove_suffix", {BadText, false, ""}},
    {"basic_string::substr", {BadText, false, "checked_substr"}},
    {"basic_string::insert", {BadText, true, "try_insert"}},
    {"basic_string::erase", {BadText, false, ""}},
    {"basic_string::replace", {BadText, true, "try_replace"}},
    {"basic_string::append", {"", true, "try_append"}},
    {"basic_string::operator+=", {"", true, "try_append"}},
    {"basic_string::assign", {"", true, "try_assign"}},
    {"basic_string::operator=", {"", true, "try_assign"}},
    {"basic_string::push",
     {"if the value isn't a Unicode scalar value", true, "try_push"}},
    {"basic_string::push_back",
     {"if the code unit isn't a whole character", true, "try_push_back"}},
    {"basic_string::resize", {BadText, true, "try_resize"}},
    {"basic_string::reserve", {"", true, "try_reserve"}},
    {"basic_string::shrink_to_fit", {"", true, "try_shrink_to_fit"}},
    {"basic_string::to_upper", {"", true, "try_to_upper"}},
    {"basic_string::to_lower", {"", true, "try_to_lower"}},
    {"basic_string::basic_string", {"", true, "try_clone"}},
    // Maps and sets
    {"map::operator[]", {NoKey, false, "get"}},
    {"map::insert", {"", true, "try_insert"}},
    {"map::get_or_insert", {"", true, "try_get_or_insert"}},
    {"map::map", {"", true, "try_clone"}},
    {"flat_map::operator[]", {NoKey, false, "get"}},
    {"flat_map::insert", {"", true, "try_insert"}},
    {"flat_map::get_or_insert", {"", true, "try_get_or_insert"}},
    {"flat_map::flat_map", {"", true, "try_clone"}},
    {"unordered_map::operator[]", {NoKey, false, "get"}},
    {"unordered_map::insert", {"", true, "try_insert"}},
    {"unordered_map::get_or_insert", {"", true, "try_get_or_insert"}},
    {"unordered_map::reserve", {"", true, "try_reserve"}},
    {"unordered_map::unordered_map", {"", true, "try_clone"}},
    {"set::insert", {"", true, "try_insert"}},
    {"set::set", {"", true, "try_clone"}},
    {"flat_set::insert", {"", true, "try_insert"}},
    {"flat_set::flat_set", {"", true, "try_clone"}},
    {"unordered_set::insert", {"", true, "try_insert"}},
    {"unordered_set::reserve", {"", true, "try_reserve"}},
    {"unordered_set::unordered_set", {"", true, "try_clone"}},
    // optional and expected
    {"optional::or_panic", {NoValue, false, "match' or 'unwrap_or"}},
    {"optional::expect", {NoValue, false, "match' or 'unwrap_or"}},
    {"optional::unwrap", {NoValue, false, "match' or 'unwrap_or"}},
    {"expected::or_panic", {"if it holds an error", false, "match"}},
    {"expected::expect", {"if it holds an error", false, "match"}},
    {"expected::unwrap", {"if it holds an error", false, "match"}},
    {"expected::err_or_panic", {"if it holds a value", false, "match"}},
    {"expected::unwrap_err", {"if it holds a value", false, "match"}},
    // Smart pointers and cells
    {"box::box", {"", true, "try_new' or 'try_clone"}},
    {"rc::rc", {"", true, "try_new"}},
    {"rc::make_mut", {"", true, "try_make_mut"}},
    {"arc::arc", {"", true, "try_new"}},
    {"arc::make_mut", {"", true, "try_make_mut"}},
    {"ref_cell::borrow", {Borrowed, false, "try_borrow"}},
    {"ref_cell::borrow_mut", {Borrowed, false, "try_borrow_mut"}},
    // Time
    {"duration::operator+", {Overflow, false, "checked_add"}},
    {"duration::operator-", {Overflow, false, "checked_sub"}},
    {"duration::operator*", {Overflow, false, "checked_mul"}},
    {"duration::operator/",
     {"if the divisor is zero or the result is out of range", false,
      "checked_div"}},
    // Functions that are not members
    {"subslice", {Bounds, false, "checked_subslice"}},
    {"split_at", {Bounds, false, "checked_split_at"}},
    {"rotate", {Bounds, false, "try_rotate"}},
    {"nth_element", {Bounds, false, "try_nth_element"}},
    {"partial_sort", {Bounds, false, "try_partial_sort"}},
    {"copy", {Lengths, false, "try_copy"}},
    {"swap_ranges", {Lengths, false, "try_swap_ranges"}},
    {"sum", {Overflow, false, "checked_sum"}},
    {"product", {Overflow, false, "checked_product"}},
    {"abs", {Overflow, false, "checked_abs"}},
    {"format",
     {"for a bad width from an argument", true, "try_format"}},
    {"to_string", {"", true, "try_to_string"}},
    {"display_string", {"", true, "try_display_string"}},
    {"channel", {"if the capacity is zero", true, "try_channel"}},
    {"panic", {"always", false, ""}},
};

} // namespace

/// Whether \p DC is the namespace std2 or inside it.
static bool isInStd2(const DeclContext *DC) {
  for (; DC; DC = DC->getParent())
    if (const auto *NS = dyn_cast<NamespaceDecl>(DC))
      if (NS->getParent()->isTranslationUnit() && NS->getIdentifier() &&
          NS->getName() == "std2")
        return true;
  return false;
}

/// The name \p FD is listed under: "vector::push_back", "format", or empty
/// for a function that has no such name.
static std::string keyOf(const FunctionDecl *FD) {
  std::string Name;
  if (FD->isOverloadedOperator())
    Name = (Twine("operator") +
            getOperatorSpelling(FD->getOverloadedOperator()))
               .str();
  else if (isa<CXXConstructorDecl>(FD))
    Name = cast<CXXConstructorDecl>(FD)->getParent()->getNameAsString();
  else if (FD->getIdentifier())
    Name = FD->getName().str();
  else
    return {};
  if (const auto *Method = dyn_cast<CXXMethodDecl>(FD))
    return Method->getParent()->getNameAsString() + "::" + Name;
  return Name;
}

/// Whether \p Ctor makes its object from a borrow of another of the class,
/// as `cpy` does. Every other constructor of a container makes an empty one
/// or takes its elements from a braced list.
static bool isCloningConstructor(const CXXConstructorDecl *Ctor) {
  if (Ctor->getNumParams() != 1)
    return false;
  const auto *Borrow =
      Ctor->getParamDecl(0)->getType()->getAs<BorrowType>();
  if (!Borrow)
    return false;
  const ASTContext &Ctx = Ctor->getASTContext();
  return ASTContext::hasSameUnqualifiedType(
      Borrow->getPointeeType(), Ctx.getCanonicalTagType(Ctor->getParent()));
}

PanickingCallCheck::PanickingCallCheck(StringRef Name,
                                       ClangTidyContext *Context)
    : ClangTidyCheck(Name, Context),
      AllocationFailure(Options.get("AllocationFailure", false)) {
  for (const NamedEntry &N : Table)
    Entries.try_emplace(N.Name, N.E);
}

void PanickingCallCheck::storeOptions(ClangTidyOptions::OptionMap &Opts) {
  Options.store(Opts, "AllocationFailure", AllocationFailure);
}

void PanickingCallCheck::registerMatchers(MatchFinder *Finder) {
  Finder->addMatcher(callExpr(unless(isExpansionInSystemHeader()),
                              callee(functionDecl().bind("callee")))
                         .bind("call"),
                     this);
  Finder->addMatcher(
      cxxConstructExpr(unless(isExpansionInSystemHeader())).bind("construct"),
      this);
}

void PanickingCallCheck::report(SourceLocation Loc, StringRef Name,
                                const Entry &E) {
  bool Memory = E.Allocates && AllocationFailure;
  if (E.When.empty() && !Memory)
    return;
  std::string When = E.When.str();
  if (Memory)
    When += When.empty() ? "if memory runs out" : ", or if memory runs out";
  if (E.Instead.empty())
    diag(Loc, "'%0' panics %1; std2 has no form of it that doesn't")
        << Name << When;
  else
    diag(Loc, "'%0' panics %1; '%2' reports it instead")
        << Name << When << E.Instead;
}

void PanickingCallCheck::check(const MatchFinder::MatchResult &Result) {
  if (const auto *Call = Result.Nodes.getNodeAs<CallExpr>("call")) {
    const auto *Callee = Result.Nodes.getNodeAs<FunctionDecl>("callee");
    if (!isInStd2(Callee->getDeclContext()))
      return;
    std::string Key = keyOf(Callee);
    auto It = Entries.find(Key);
    if (It != Entries.end())
      report(Call->getExprLoc(), Key, It->second);
    return;
  }

  const auto *Construct = Result.Nodes.getNodeAs<CXXConstructExpr>("construct");
  const CXXConstructorDecl *Ctor = Construct->getConstructor();
  if (!isInStd2(Ctor->getDeclContext()))
    return;
  std::string Key = keyOf(Ctor);
  auto It = Entries.find(Key);
  if (It == Entries.end())
    return;
  // Of the containers' constructors only a copy allocates here; a box, an rc
  // and an arc allocate for the value they are given, and an rc or arc made
  // from another shares its allocation.
  StringRef Class = Ctor->getParent()->getName();
  bool Shares = Class == "rc" || Class == "arc";
  bool Wraps = Class == "box" || Shares;
  bool Cloning = isCloningConstructor(Ctor);
  if (Shares ? Cloning : (!Wraps && !Cloning))
    return;
  report(Construct->getExprLoc(), Key, It->second);
}

} // namespace clang::tidy::safecxx
