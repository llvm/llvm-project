//===--- SemaSafeCxxPortability.cpp - Portability to Rust -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file finds the constructs of Safe C++ that have no Rust equivalent, and
// writes the report that a port to Rust starts from.
//
//===----------------------------------------------------------------------===//

#include "SafeCxxSemaUtils.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/StmtCXX.h"
#include "clang/Basic/DiagnosticSema.h"
#include "clang/Basic/SourceManager.h"
#include "clang/Sema/Sema.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SaveAndRestore.h"

using namespace clang;
using namespace clang::safecxx;

//===----------------------------------------------------------------------===//
// Rust portability
//===----------------------------------------------------------------------===//

namespace {
/// The constructs with no Rust equivalent (RUST_MAPPING.md), in the order of
/// warn_safecxx_not_rust_portable's selects.
enum class NonPortable : unsigned {
  BaseClass,
  VirtualFunction,
  Overload,
  DefaultArgument,
  ConvertingConstructor,
  ConversionOperator,
  Throw,
  Try,
  Reference,
  UnconstrainedTemplate,
  Goto,
  Friend,
  MutableMember,
  GlobalVariable,
  StaticLocal,
  Relocation,
  Union,
  VariadicTemplate,
};

/// Whether \p St applies an operation to a value of a template type parameter
/// that only the argument's type can resolve: a member access or an
/// operator, which a Rust generic needs a trait bound for.
bool usesTemplateTypeOperation(const Stmt *St) {
  if (!St)
    return false;
  auto IsParamTyped = [](const Expr *E) {
    if (!E)
      return false;
    QualType T = E->getType().getNonReferenceType();
    if (const auto *BT = T->getAs<BorrowType>())
      T = BT->getPointeeType();
    return T->isTemplateTypeParmType();
  };
  if (isa<CXXDependentScopeMemberExpr>(St))
    return true;
  if (const auto *BO = dyn_cast<BinaryOperator>(St);
      BO && BO->isTypeDependent() &&
      (IsParamTyped(BO->getLHS()) || IsParamTyped(BO->getRHS())))
    return true;
  if (const auto *UO = dyn_cast<UnaryOperator>(St);
      UO && UO->isTypeDependent() && IsParamTyped(UO->getSubExpr()))
    return true;
  if (const auto *OCE = dyn_cast<CXXOperatorCallExpr>(St);
      OCE && OCE->isTypeDependent() &&
      llvm::any_of(OCE->arguments(), IsParamTyped))
    return true;
  for (const Stmt *Child : St->children())
    if (usesTemplateTypeOperation(Child))
      return true;
  return false;
}

class RustPortabilityChecker
    : public RecursiveASTVisitor<RustPortabilityChecker> {
  using Base = RecursiveASTVisitor<RustPortabilityChecker>;

public:
  struct Finding {
    NonPortable Kind;
    SourceLocation Loc;
  };

  /// For the port report: the functions and classes in code with the
  /// safety feature, by canonical declaration, and what each has that
  /// doesn't port; mutable globals are listed with their findings.
  llvm::SetVector<const FunctionDecl *> Functions;
  llvm::SetVector<const CXXRecordDecl *> Records;
  llvm::SetVector<const VarDecl *> Globals;
  llvm::DenseMap<const Decl *, SmallVector<Finding, 2>> Findings;

private:
  Sema &S;
  bool Diagnose;
  bool Collect;
  /// The innermost function or class whose declaration is being walked.
  const Decl *Owner = nullptr;

  bool isChecked(SourceLocation Loc) const {
    return Loc.isValid() && !S.getSourceManager().isInSystemHeader(Loc) &&
           S.isSafeCxxSafetyOn(Loc);
  }

  void report(SourceLocation Loc, NonPortable K, const Decl *For = nullptr) {
    if (!isChecked(Loc))
      return;
    if (Diagnose)
      S.Diag(Loc, diag::warn_safecxx_not_rust_portable) << unsigned(K);
    if (Collect && (For || Owner))
      Findings[For ? For : Owner].push_back({K, Loc});
  }

  static const Decl *ownerOf(const Decl *D) {
    if (const auto *FTD = dyn_cast<FunctionTemplateDecl>(D))
      D = FTD->getTemplatedDecl();
    else if (const auto *CTD = dyn_cast<ClassTemplateDecl>(D))
      D = CTD->getTemplatedDecl();
    if (isa<FunctionDecl, CXXRecordDecl>(D))
      return D->getCanonicalDecl();
    return nullptr;
  }

  /// Interfaces and impls are the dialect's traits; closures are Rust's.
  static bool isPortableRecord(const DeclContext *DC) {
    const auto *RD = dyn_cast_or_null<CXXRecordDecl>(DC);
    return RD && (RD->isLambda() || isSafeCxxInterface(RD) ||
                  isSafeCxxImplRecord(RD));
  }

  /// Whether the function's name has other functions in its scope.
  static bool isOverloaded(const FunctionDecl *FD) {
    DeclarationName Name = FD->getDeclName();
    if (!Name.isIdentifier())
      return false;
    llvm::SmallPtrSet<const Decl *, 4> Distinct;
    for (const NamedDecl *ND :
         FD->getDeclContext()->getRedeclContext()->lookup(Name)) {
      ND = ND->getUnderlyingDecl();
      if (const auto *FTD = dyn_cast<FunctionTemplateDecl>(ND))
        Distinct.insert(FTD->getCanonicalDecl());
      else if (const auto *Fn = dyn_cast<FunctionDecl>(ND))
        Distinct.insert(
            Fn->getDescribedFunctionTemplate()
                ? static_cast<const Decl *>(
                      Fn->getDescribedFunctionTemplate()->getCanonicalDecl())
                : Fn->getCanonicalDecl());
    }
    return Distinct.size() > 1;
  }

public:
  RustPortabilityChecker(Sema &S, bool Diagnose, bool Collect)
      : S(S), Diagnose(Diagnose), Collect(Collect) {}

  bool shouldVisitImplicitCode() const { return false; }
  bool shouldVisitTemplateInstantiations() const { return false; }

  bool TraverseDecl(Decl *D) {
    if (!D || D->isImplicit())
      return true;
    const Decl *Saved = Owner;
    if (const Decl *O = ownerOf(D))
      Owner = O;
    bool Result = Base::TraverseDecl(D);
    Owner = Saved;
    return Result;
  }

  bool VisitCXXRecordDecl(CXXRecordDecl *RD) {
    if (Collect && RD->isThisDeclarationADefinition() && !RD->isLambda() &&
        !isSafeCxxInterface(RD) && !isSafeCxxImplRecord(RD) &&
        isChecked(RD->getLocation()))
      Records.insert(cast<CXXRecordDecl>(RD->getCanonicalDecl()));
    if (!RD->isThisDeclarationADefinition() || RD->isLambda() ||
        RD->isChoice() || isSafeCxxInterface(RD) || isSafeCxxImplRecord(RD))
      return true;
    if (RD->isUnion() && !cast<Decl>(RD->getDeclContext())->isImplicit() &&
        !(isa<TagDecl>(RD->getDeclContext()) &&
          cast<TagDecl>(RD->getDeclContext())->isChoice()))
      report(RD->getLocation(), NonPortable::Union);
    if (RD->getNumBases())
      report(RD->bases_begin()->getBeginLoc(), NonPortable::BaseClass);
    return true;
  }

  bool VisitFunctionDecl(FunctionDecl *FD) {
    if (isa<CXXDeductionGuideDecl>(FD))
      return true;
    if (Collect && isChecked(FD->getLocation()) &&
        !(isa<CXXMethodDecl>(FD) &&
          cast<CXXMethodDecl>(FD)->getParent()->isLambda()) &&
        !isSafeCxxInterface(dyn_cast<Decl>(FD->getDeclContext())))
      Functions.insert(FD->getCanonicalDecl());
    // A user-defined relocation is reported where its body is.
    if (FD->getOverloadedOperator() == OO_Rel &&
        FD->doesThisDeclarationHaveABody() && !FD->isDefaulted() &&
        !FD->isDeleted() && !FD->hasAttr<SafeCxxSpecialDefinitionAttr>())
      report(FD->getLocation(), NonPortable::Relocation);
    if (!FD->isFirstDecl())
      return true;
    const DeclContext *Parent = FD->getDeclContext();
    bool InLambda =
        isa<CXXRecordDecl>(Parent) && cast<CXXRecordDecl>(Parent)->isLambda();
    bool InDialectRecord = isPortableRecord(Parent) && !InLambda;

    for (const ParmVarDecl *P : FD->parameters()) {
      if (P->hasDefaultArg() && !P->hasInheritedDefaultArg())
        report(P->getLocation(), NonPortable::DefaultArgument);
    }

    const auto *MD = dyn_cast<CXXMethodDecl>(FD);
    bool CopyOrMove =
        MD &&
        (MD->isCopyAssignmentOperator() || MD->isMoveAssignmentOperator() ||
         (isa<CXXConstructorDecl>(MD) &&
          cast<CXXConstructorDecl>(MD)->isCopyOrMoveConstructor()));
    if (!CopyOrMove && !InDialectRecord) {
      for (const ParmVarDecl *P : FD->parameters())
        if (P->getType()->isReferenceType())
          report(P->getLocation(), NonPortable::Reference);
      if (FD->getReturnType()->isReferenceType())
        report(FD->getLocation(), NonPortable::Reference);
    }

    if (InLambda || InDialectRecord)
      return true;
    if (MD && MD->isVirtual())
      report(MD->getLocation(), NonPortable::VirtualFunction);
    if (const auto *Ctor = dyn_cast<CXXConstructorDecl>(FD);
        Ctor && !Ctor->isExplicit() && !Ctor->isCopyOrMoveConstructor() &&
        Ctor->isConvertingConstructor(/*AllowExplicit=*/false) &&
        Ctor->getMinRequiredArguments() <= 1 && Ctor->getNumParams() >= 1)
      report(Ctor->getLocation(), NonPortable::ConvertingConstructor);
    if (const auto *Conv = dyn_cast<CXXConversionDecl>(FD);
        Conv && !Conv->isExplicit())
      report(Conv->getLocation(), NonPortable::ConversionOperator);
    if (!isa<CXXConstructorDecl>(FD) && isOverloaded(FD))
      report(FD->getLocation(), NonPortable::Overload);
    return true;
  }

  bool VisitFunctionTemplateDecl(FunctionTemplateDecl *FTD) {
    if (!FTD->isFirstDecl() || isPortableRecord(FTD->getDeclContext()))
      return true;
    const TemplateParameterList *TPL = FTD->getTemplateParameters();
    if (TPL->hasParameterPack())
      report(FTD->getLocation(), NonPortable::VariadicTemplate);
    const FunctionDecl *FD = FTD->getTemplatedDecl();
    bool Constrained = TPL->getRequiresClause() ||
                       FD->getTrailingRequiresClause() ||
                       llvm::any_of(*TPL, [](const NamedDecl *P) {
                         const auto *TTP = dyn_cast<TemplateTypeParmDecl>(P);
                         return TTP && TTP->hasTypeConstraint();
                       });
    if (!Constrained && FD->hasBody() &&
        usesTemplateTypeOperation(FD->getBody()))
      report(FTD->getLocation(), NonPortable::UnconstrainedTemplate);
    return true;
  }

  bool VisitClassTemplateDecl(ClassTemplateDecl *CTD) {
    if (CTD->isFirstDecl() && !isSafeCxxInterface(CTD) &&
        CTD->getTemplateParameters()->hasParameterPack())
      report(CTD->getLocation(), NonPortable::VariadicTemplate);
    return true;
  }

  bool VisitFieldDecl(FieldDecl *FD) {
    if (FD->isMutable())
      report(FD->getLocation(), NonPortable::MutableMember);
    return true;
  }

  bool VisitVarDecl(VarDecl *VD) {
    if (isa<ParmVarDecl>(VD) || !VD->isFirstDecl() || VD->isConstexpr() ||
        VD->getType().isConstQualified())
      return true;
    if (VD->isStaticLocal()) {
      report(VD->getLocation(), NonPortable::StaticLocal);
    } else if (VD->hasGlobalStorage()) {
      report(VD->getLocation(), NonPortable::GlobalVariable, VD);
      if (Collect && isChecked(VD->getLocation()))
        Globals.insert(VD);
    }
    return true;
  }

  bool VisitFriendDecl(FriendDecl *FD) {
    report(FD->getLocation(), NonPortable::Friend);
    return true;
  }

  bool VisitCXXThrowExpr(CXXThrowExpr *E) {
    report(E->getThrowLoc(), NonPortable::Throw);
    return true;
  }

  bool VisitCXXTryStmt(CXXTryStmt *St) {
    report(St->getTryLoc(), NonPortable::Try);
    return true;
  }

  bool VisitGotoStmt(GotoStmt *St) {
    report(St->getGotoLoc(), NonPortable::Goto);
    return true;
  }

  bool VisitIndirectGotoStmt(IndirectGotoStmt *St) {
    report(St->getGotoLoc(), NonPortable::Goto);
    return true;
  }
};
} // namespace

//===----------------------------------------------------------------------===//
// Rust port report (-fsafecxx-port-report)
//===----------------------------------------------------------------------===//

namespace {
/// The report's name for each NonPortable kind, and a description.
const char *const NonPortableIds[] = {
    "base_class",
    "virtual_function",
    "overload",
    "default_argument",
    "converting_constructor",
    "conversion_operator",
    "throw",
    "try",
    "reference",
    "unconstrained_template",
    "goto",
    "friend",
    "mutable_member",
    "global_variable",
    "static_local",
    "relocation",
    "union",
    "variadic_template",
};
const char *const NonPortableDescriptions[] = {
    "a base class",
    "a virtual function",
    "an overloaded function",
    "a default argument",
    "an implicit converting constructor",
    "an implicit conversion operator",
    "a throw expression",
    "a try statement",
    "a C++ reference in a function signature",
    "a template whose type parameters have no interface constraints",
    "a goto statement",
    "a friend declaration",
    "a 'mutable' member",
    "a mutable global variable",
    "a mutable static local variable",
    "a user-defined relocation",
    "a union",
    "a variadic template",
};
static_assert(std::size(NonPortableIds) ==
                  unsigned(NonPortable::VariadicTemplate) + 1 &&
              std::size(NonPortableDescriptions) == std::size(NonPortableIds));

/// Writes the report: each function and class in code with the safety
/// feature, whether it can be ported to Rust (RUST_MAPPING.md), and the
/// Rust form of each signature.
class PortReportWriter {
  ASTContext &Ctx;
  const SourceManager &SM;
  const RustPortabilityChecker &Checker;
  llvm::json::OStream &J;

  /// The lifetime parameters of the function or class whose signature is
  /// being written, to name lifetime arguments.
  const FunctionLifetimeInfo *Info = nullptr;
  std::optional<ArrayRef<const IdentifierInfo *>> ClassNames;

  /// The most types one Rust type spelling visits.
  static constexpr unsigned MaxTypeNodes = 256;
  unsigned Depth = 0;
  unsigned Nodes = 0;

public:
  PortReportWriter(Sema &S, const RustPortabilityChecker &Checker,
                   llvm::json::OStream &J)
      : Ctx(S.Context), SM(S.getSourceManager()), Checker(Checker), J(J) {}

  std::string location(SourceLocation Loc) const {
    PresumedLoc P = SM.getPresumedLoc(SM.getExpansionLoc(Loc));
    if (P.isInvalid())
      return "";
    return (llvm::Twine(P.getFilename()) + ":" + llvm::Twine(P.getLine()) +
            ":" + llvm::Twine(P.getColumn()))
        .str();
  }

  std::string functionLifetimeName(unsigned Index) const {
    if (Info && Index < Info->getNumParams())
      if (const IdentifierInfo *II = Info->getParamName(Index))
        return "'" + II->getName().str();
    return "'l" + std::to_string(Index);
  }

  std::string lifetimeName(const LifetimeArg &A) const {
    switch (A.getKind()) {
    case LifetimeArg::Static:
      return "'static";
    case LifetimeArg::FunctionParam:
      if (A.getDepth() == 0)
        return functionLifetimeName(A.getIndex());
      break;
    case LifetimeArg::ClassParam:
      if (ClassNames && A.getIndex() < ClassNames->size() &&
          (*ClassNames)[A.getIndex()])
        return "'" + (*ClassNames)[A.getIndex()]->getName().str();
      return "'c" + std::to_string(A.getIndex());
    default:
      break;
    }
    return "'_";
  }

  /// The Rust spelling of \p T, taking the lifetime arguments of its
  /// positions (in ASTContext::collectLifetimeArgs order) from \p Args.
  std::string rustType(QualType T, ArrayRef<LifetimeArg> &Args) {
    auto Next = [&]() -> std::optional<LifetimeArg> {
      if (Args.empty())
        return std::nullopt;
      LifetimeArg A = Args.front();
      Args = Args.drop_front();
      return A;
    };
    auto RefPrefix = [&](std::optional<LifetimeArg> A, bool Const) {
      std::string L = A ? lifetimeName(*A) : "'_";
      std::string Out = "&";
      if (L != "'_")
        Out += L + " ";
      if (!Const)
        Out += "mut ";
      return Out;
    };
    // Each spelling is bounded: types built by repeated template arguments
    // grow exponentially when spelled out.
    if (Depth == 0)
      Nodes = 0;
    if (T.isNull() || ++Nodes > MaxTypeNodes)
      return "?";
    llvm::SaveAndRestore<unsigned> Nest(Depth, Depth + 1);
    if (T->isVoidType())
      return "()";
    if (const auto *TTP = T->getAs<TemplateTypeParmType>())
      if (const IdentifierInfo *II = TTP->getIdentifier())
        return II->getName().str();
    if (const auto *BT = T->getAs<BorrowType>()) {
      std::optional<LifetimeArg> Own = Next();
      QualType P = BT->getPointeeType();
      std::string Prefix = RefPrefix(Own, P.isConstQualified());
      return Prefix + rustType(P.getUnqualifiedType(), Args);
    }
    if (const auto *PT = T->getAs<PointerType>()) {
      QualType P = PT->getPointeeType();
      if (const auto *FPT = P->getAs<FunctionProtoType>()) {
        ArrayRef<LifetimeArg> None;
        std::string Out = "fn(";
        for (unsigned I = 0; I != FPT->getNumParams(); ++I) {
          if (I)
            Out += ", ";
          Out += rustType(FPT->getParamType(I), None);
        }
        Out += ")";
        if (!FPT->getReturnType()->isVoidType())
          Out += " -> " + rustType(FPT->getReturnType(), None);
        return Out;
      }
      return std::string(P.isConstQualified() ? "*const " : "*mut ") +
             rustType(P.getUnqualifiedType(), Args);
    }
    if (const auto *RT = T->getAs<ReferenceType>()) {
      QualType P = RT->getPointeeType();
      return RefPrefix(std::nullopt, P.isConstQualified()) +
             rustType(P.getUnqualifiedType(), Args);
    }
    QualType Elt;
    uint64_t Length;
    if (Ctx.getSafeCxxArrayElements(T, Elt, Length))
      return "[" + rustType(Elt.getUnqualifiedType(), Args) + "; " +
             std::to_string(Length) + "]";
    if (T->isSafeCxxSliceType())
      return "[" +
             rustType(Ctx.getSafeCxxSliceElementType(T).getUnqualifiedType(),
                      Args) +
             "]";
    if (const auto *BT = T->getAs<BuiltinType>()) {
      if (BT->isBooleanType())
        return "bool";
      if (BT->getKind() == BuiltinType::Float)
        return "f32";
      if (BT->isFloatingPoint())
        return "f64";
      if (BT->isNullPtrType())
        return "*const ()";
      if (BT->isInteger())
        return (BT->isSignedInteger() ? "i" : "u") +
               std::to_string(Ctx.getTypeSize(T));
      return "?";
    }
    if (const auto *ET = T->getAs<EnumType>())
      return ET->getDecl()->getQualifiedNameAsString();
    if (const auto *RD = T->getAsCXXRecordDecl())
      return rustRecord(RD, Args);
    return "?";
  }

  std::string rustRecord(const CXXRecordDecl *RD, ArrayRef<LifetimeArg> &Args) {
    unsigned N = Ctx.getNumClassLifetimeParams(RD);
    unsigned NumNamed = 0;
    if (auto Named = Ctx.getClassLifetimeParams(RD))
      NumNamed = Named->size();
    ArrayRef<LifetimeArg> Mine = Args.take_front(N);
    Args = Args.drop_front(std::min<size_t>(N, Args.size()));
    std::vector<std::string> Lifetimes;
    for (unsigned I = 0; I != NumNamed && I < Mine.size(); ++I)
      Lifetimes.push_back(lifetimeName(Mine[I]));
    // The invented lifetimes are those of the type arguments, in order.
    ArrayRef<LifetimeArg> Invented =
        Mine.drop_front(std::min<size_t>(NumNamed, Mine.size()));
    std::vector<std::string> TypeArgs;
    if (const auto *Spec = dyn_cast<ClassTemplateSpecializationDecl>(RD))
      for (const TemplateArgument &A : Spec->getTemplateArgs().asArray()) {
        auto AddType = [&](const TemplateArgument &Arg) {
          if (Arg.getKind() == TemplateArgument::Type)
            TypeArgs.push_back(rustType(Arg.getAsType(), Invented));
        };
        if (A.getKind() == TemplateArgument::Pack)
          for (const TemplateArgument &P : A.pack_elements())
            AddType(P);
        else
          AddType(A);
      }
    auto Generic = [&](StringRef Name) {
      std::vector<std::string> All = Lifetimes;
      All.insert(All.end(), TypeArgs.begin(), TypeArgs.end());
      if (All.empty())
        return Name.str();
      return (Name + "<" + llvm::join(All, ", ") + ">").str();
    };

    const auto *NS = dyn_cast<NamespaceDecl>(RD->getDeclContext());
    if (NS && NS->getName() == "std2") {
      StringRef Name = RD->getName();
      std::string L = Lifetimes.empty() ? "'_" : Lifetimes.front();
      auto Arg = [&](unsigned I) {
        return I < TypeArgs.size() ? TypeArgs[I] : std::string("?");
      };
      if (Name == "tuple")
        return TypeArgs.size() == 1 ? "(" + TypeArgs[0] + ",)"
                                    : "(" + llvm::join(TypeArgs, ", ") + ")";
      if (Name == "basic_string_view")
        return "&" + (L == "'_" ? std::string() : L + " ") + "str";
      if (Name == "string_constant")
        return "&'static str";
      if (Name == "basic_string")
        return "String";
      if (Name == "thread")
        return "std::thread::JoinHandle<()>";
      if (Name == "atomic") {
        std::string Inner = Arg(0);
        if (!Inner.empty())
          Inner[0] = llvm::toUpper(Inner[0]);
        return "std::sync::atomic::Atomic" + Inner;
      }
      if (Name == "slice_iterator")
        return "std::slice::Iter<" + L + ", " + Arg(0) + ">";
      // The default order and hash of a container are its key type's own in
      // Rust. One with an order of its own has no counterpart there.
      static const std::pair<const char *, const char *> Keyed[] = {
          {"map", "std::collections::BTreeMap"},
          {"set", "std::collections::BTreeSet"},
          {"unordered_map", "std::collections::HashMap"},
          {"unordered_set", "std::collections::HashSet"},
      };
      for (auto [Cxx, Rust] : Keyed)
        if (Name == Cxx && !TypeArgs.empty() &&
            (TypeArgs.back() == "std2::less<" + Arg(0) + ">" ||
             TypeArgs.back() == "std2::hash<" + Arg(0) + ">")) {
          TypeArgs.pop_back();
          return Generic(Rust);
        }
      static const std::pair<const char *, const char *> Simple[] = {
          {"box", "Box"},
          {"vector", "Vec"},
          {"optional", "Option"},
          {"expected", "Result"},
          {"rc", "std::rc::Rc"},
          {"arc", "std::sync::Arc"},
          {"cell", "std::cell::Cell"},
          {"ref_cell", "std::cell::RefCell"},
          {"unsafe_cell", "std::cell::UnsafeCell"},
          {"mutex", "std::sync::Mutex"},
          {"shared_mutex", "std::sync::RwLock"},
          {"manually_drop", "std::mem::ManuallyDrop"},
      };
      for (auto [Cxx, Rust] : Simple)
        if (Name == Cxx)
          return Generic(Rust);
    }
    return Generic(RD->getQualifiedNameAsString());
  }

  void writeFindings(const Decl *D) {
    J.attributeBegin("reasons");
    J.arrayBegin();
    auto It = Checker.Findings.find(D);
    if (It != Checker.Findings.end())
      for (const RustPortabilityChecker::Finding &F : It->second) {
        J.objectBegin();
        J.attribute("kind", NonPortableIds[unsigned(F.Kind)]);
        J.attribute("message", NonPortableDescriptions[unsigned(F.Kind)]);
        J.attribute("location", location(F.Loc));
        J.objectEnd();
      }
    J.arrayEnd();
    J.attributeEnd();
  }

  bool hasFindings(const Decl *D) const {
    auto It = Checker.Findings.find(D);
    return It != Checker.Findings.end() && !It->second.empty();
  }

  void writeFunction(const FunctionDecl *Canon) {
    const FunctionDecl *FD = Canon;
    if (const FunctionDecl *Def = Canon->getDefinition())
      FD = Def;
    const auto *FPT = FD->getType()->getAs<FunctionProtoType>();
    const auto *MD = dyn_cast<CXXMethodDecl>(FD);
    Info = FPT ? FPT->getLifetimeInfo() : nullptr;
    ClassNames =
        MD ? Ctx.getClassLifetimeParams(MD->getParent()) : std::nullopt;

    J.objectBegin();
    J.attribute("name", FD->getQualifiedNameAsString());
    J.attribute("location", location(FD->getLocation()));
    const char *Kind = "function";
    if (isa<CXXConstructorDecl>(FD))
      Kind = "constructor";
    else if (isa<CXXDestructorDecl>(FD))
      Kind = "destructor";
    else if (isa<CXXConversionDecl>(FD))
      Kind = "conversion";
    else if (FD->isOverloadedOperator())
      Kind = "operator";
    else if (MD)
      Kind = MD->isStatic() ? "associated_function" : "method";
    J.attribute("kind", Kind);
    if (MD)
      J.attribute("class", MD->getParent()->getQualifiedNameAsString());
    if (MD && isSafeCxxImplRecord(MD->getParent()))
      J.attribute("impl", true);
    J.attribute("safe", FPT && FPT->isSafe());
    J.attribute("defined", FD->isThisDeclarationADefinition());
    J.attribute("portable", !hasFindings(Canon));
    writeFindings(Canon);

    // Generics and lifetimes.
    J.attributeBegin("generics");
    J.arrayBegin();
    if (const FunctionTemplateDecl *FTD = FD->getDescribedFunctionTemplate())
      for (const NamedDecl *P : *FTD->getTemplateParameters())
        J.value(P->getName());
    J.arrayEnd();
    J.attributeEnd();
    J.attributeBegin("lifetimes");
    J.arrayBegin();
    if (Info)
      for (unsigned I = 0; I != Info->getNumParams(); ++I)
        J.value(functionLifetimeName(I));
    J.arrayEnd();
    J.attributeEnd();
    J.attributeBegin("where");
    J.arrayBegin();
    if (Info)
      for (const LifetimeConstraint &C : Info->getConstraints())
        J.value(
            functionLifetimeName(C.Longer) + ": " +
            (C.Shorter == LifetimeConstraint::Static ? std::string("'static")
             : LifetimeConstraint::isClassParam(C.Shorter)
                 ? lifetimeName(LifetimeArg::getClassParam(
                       LifetimeConstraint::classParamIndex(C.Shorter), nullptr))
                 : functionLifetimeName(C.Shorter)));
    J.arrayEnd();
    J.attributeEnd();

    // The signature, with the lifetime arguments of each position.
    ArrayRef<LifetimeArg> Fingerprint;
    if (Info)
      Fingerprint = Info->getArgs();
    SmallVector<ArrayRef<LifetimeArg>, 4> ParamArgs;
    ArrayRef<LifetimeArg> ResultArgs;
    {
      size_t Pos = 0;
      bool Fits = !FD->getReturnType()->isUndeducedType();
      SmallVector<LifetimeArg, 4> Scratch;
      auto Count = [&](QualType T) {
        Scratch.clear();
        if (!T->isDependentType())
          Ctx.collectLifetimeArgs(T, Scratch);
        return Scratch.size();
      };
      for (const ParmVarDecl *P : FD->parameters()) {
        size_t N = Count(P->getType());
        ParamArgs.push_back(Pos + N <= Fingerprint.size()
                                ? Fingerprint.slice(Pos, N)
                                : ArrayRef<LifetimeArg>());
        Pos += N;
      }
      size_t N = Fits ? Count(FD->getReturnType()) : 0;
      if (Fits && Pos + N == Fingerprint.size())
        ResultArgs = Fingerprint.slice(Pos, N);
      else if (Pos + N != Fingerprint.size())
        ParamArgs.assign(ParamArgs.size(), ArrayRef<LifetimeArg>());
    }

    unsigned First = 0;
    std::string Receiver;
    if (MD && MD->isExplicitObjectMemberFunction() && FD->getNumParams()) {
      QualType Self = FD->getParamDecl(0)->getType();
      if (const auto *BT = Self->getAs<BorrowType>()) {
        // The borrow's lifetime is the first of its arguments.
        std::string Lifetime;
        if (!ParamArgs.empty() && !ParamArgs[0].empty())
          Lifetime = lifetimeName(ParamArgs[0].front()) + " ";
        Receiver =
            "&" + Lifetime +
            (BT->getPointeeType().isConstQualified() ? "self" : "mut self");
      } else
        Receiver = "self";
      First = 1;
    } else if (MD && MD->isInstance() && !isa<CXXConstructorDecl>(MD)) {
      Receiver = MD->isConst() ? "&self" : "&mut self";
    }
    if (Receiver.empty())
      J.attribute("receiver", nullptr);
    else
      J.attribute("receiver", Receiver);

    J.attributeBegin("params");
    J.arrayBegin();
    for (unsigned I = First; I < FD->getNumParams(); ++I) {
      const ParmVarDecl *P = FD->getParamDecl(I);
      ArrayRef<LifetimeArg> Args = ParamArgs[I];
      J.objectBegin();
      J.attribute("name", P->getName());
      J.attribute("type", P->getType().getAsString(Ctx.getPrintingPolicy()));
      J.attribute("rust", rustType(P->getType(), Args));
      J.attribute("passing", passingMode(P->getType()));
      J.objectEnd();
    }
    J.arrayEnd();
    J.attributeEnd();

    J.attributeBegin("result");
    J.objectBegin();
    QualType R = isa<CXXConstructorDecl>(FD) ? QualType() : FD->getReturnType();
    if (R.isNull()) {
      J.attribute("type", nullptr);
      J.attribute("rust", "Self");
    } else {
      ArrayRef<LifetimeArg> Args = ResultArgs;
      J.attribute("type", R.getAsString(Ctx.getPrintingPolicy()));
      J.attribute("rust", rustType(R, Args));
    }
    J.objectEnd();
    J.attributeEnd();

    // What it calls outside the system headers: functions to port first or
    // to bridge.
    J.attributeBegin("calls");
    J.arrayBegin();
    if (const Stmt *Body = FD->getBody()) {
      llvm::SetVector<const FunctionDecl *> Callees;
      collectCallees(Body, Callees);
      for (const FunctionDecl *Callee : Callees) {
        J.objectBegin();
        J.attribute("name", Callee->getQualifiedNameAsString());
        J.attribute("location", location(Callee->getLocation()));
        J.objectEnd();
      }
    }
    J.arrayEnd();
    J.attributeEnd();

    // Integer arithmetic whose C++ meaning a translation must keep by hand.
    J.attributeBegin("arithmetic");
    J.arrayBegin();
    if (const Stmt *Body = FD->getBody()) {
      llvm::SmallPtrSet<const Expr *, 8> LoopCounters;
      collectArithmetic(Body, LoopCounters);
    }
    J.arrayEnd();
    J.attributeEnd();
    J.objectEnd();
  }

  /// Whether \p S refers to \p VD.
  static bool mentions(const Stmt *S, const ValueDecl *VD) {
    if (!S)
      return false;
    if (const auto *DRE = dyn_cast<DeclRefExpr>(S))
      if (DRE->getDecl() == VD)
        return true;
    for (const Stmt *Child : S->children())
      if (mentions(Child, VD))
        return true;
    return false;
  }

  /// The variable a loop's increment steps, when the loop's condition
  /// tests it: such a counter stays within the bound and doesn't wrap.
  static const Expr *boundedCounterStep(const ForStmt *FS) {
    const Expr *Inc = FS->getInc();
    if (!Inc || !FS->getCond())
      return nullptr;
    Inc = Inc->IgnoreParens();
    const Expr *Target = nullptr;
    if (const auto *UO = dyn_cast<UnaryOperator>(Inc);
        UO && UO->isIncrementDecrementOp())
      Target = UO->getSubExpr();
    else if (const auto *CAO = dyn_cast<CompoundAssignOperator>(Inc);
             CAO && (CAO->getOpcode() == BO_AddAssign ||
                     CAO->getOpcode() == BO_SubAssign))
      Target = CAO->getLHS();
    const auto *DRE =
        Target ? dyn_cast<DeclRefExpr>(Target->IgnoreParenImpCasts()) : nullptr;
    if (DRE && mentions(FS->getCond(), DRE->getDecl()))
      return Inc;
    return nullptr;
  }

  bool isNarrowInteger(QualType T) const {
    return T->isIntegerType() && !T->isBooleanType() && !T->isEnumeralType() &&
           Ctx.getTypeSize(T) < Ctx.getTypeSize(Ctx.IntTy);
  }

  void writeArithmetic(const char *Kind, StringRef Op, QualType T,
                       SourceLocation Loc) {
    ArrayRef<LifetimeArg> None;
    J.objectBegin();
    J.attribute("kind", Kind);
    J.attribute("operator", Op);
    J.attribute("type",
                T.getUnqualifiedType().getAsString(Ctx.getPrintingPolicy()));
    J.attribute("rust", rustType(T.getUnqualifiedType(), None));
    J.attribute("location", location(Loc));
    J.objectEnd();
  }

  /// Lists, in source order:
  /// - unsigned_wrap: unsigned arithmetic that can wrap, which Rust's
  ///   operators check (wrapping_*, or a proof that it doesn't). At the
  ///   width of size_t only subtraction, decrement, negation and
  ///   multiplication are listed: an index or a length doesn't reach
  ///   SIZE_MAX by addition.
  /// - integer_promotion: arithmetic or shifts whose operands are narrower
  ///   than int, which C++ computes in int; done in the narrow Rust type,
  ///   they can overflow.
  void collectArithmetic(const Stmt *St,
                         llvm::SmallPtrSetImpl<const Expr *> &LoopCounters) {
    if (!St)
      return;
    if (const auto *FS = dyn_cast<ForStmt>(St))
      if (const Expr *Step = boundedCounterStep(FS))
        LoopCounters.insert(Step);
    const auto *E = dyn_cast<Expr>(St);
    if (E && !E->isTypeDependent() && !E->isValueDependent() &&
        !LoopCounters.count(E->IgnoreParens()) &&
        !(E->getType()->isIntegerType() && E->isIntegerConstantExpr(Ctx))) {
      auto Unsigned = [&](QualType T) {
        return T->isUnsignedIntegerType() && !T->isBooleanType() &&
               !T->isEnumeralType();
      };
      auto SizeWide = [&](QualType T) {
        return Ctx.getTypeSize(T) >= Ctx.getTypeSize(Ctx.getSizeType());
      };
      if (const auto *CAO = dyn_cast<CompoundAssignOperator>(E)) {
        BinaryOperatorKind Op = CAO->getOpcode();
        QualType T = CAO->getLHS()->getType();
        bool Listed = Op == BO_SubAssign || Op == BO_MulAssign ||
                      (Op == BO_AddAssign && !SizeWide(T));
        if (Unsigned(T) && Listed)
          writeArithmetic("unsigned_wrap", CAO->getOpcodeStr(), T,
                          CAO->getOperatorLoc());
        else if ((Op == BO_AddAssign || Op == BO_SubAssign ||
                  Op == BO_MulAssign || Op == BO_ShlAssign) &&
                 isNarrowInteger(T))
          writeArithmetic("integer_promotion", CAO->getOpcodeStr(), T,
                          CAO->getOperatorLoc());
      } else if (const auto *BO = dyn_cast<BinaryOperator>(E)) {
        BinaryOperatorKind Op = BO->getOpcode();
        QualType T = BO->getType();
        if (Op == BO_Add || Op == BO_Sub || Op == BO_Mul || Op == BO_Shl) {
          bool Listed =
              Op == BO_Sub || Op == BO_Mul || (Op == BO_Add && !SizeWide(T));
          if (Unsigned(T) && Listed) {
            writeArithmetic("unsigned_wrap", BO->getOpcodeStr(), T,
                            BO->getOperatorLoc());
          } else if (T->isSignedIntegerType()) {
            QualType L = BO->getLHS()->IgnoreParenImpCasts()->getType();
            QualType R = BO->getRHS()->IgnoreParenImpCasts()->getType();
            if (isNarrowInteger(L) || (Op != BO_Shl && isNarrowInteger(R)))
              writeArithmetic("integer_promotion", BO->getOpcodeStr(),
                              isNarrowInteger(L) ? L : R, BO->getOperatorLoc());
          }
        }
      } else if (const auto *UO = dyn_cast<UnaryOperator>(E)) {
        QualType T = UO->getSubExpr()->getType();
        bool Listed = UO->isDecrementOp() || UO->getOpcode() == UO_Minus ||
                      (UO->isIncrementOp() && !SizeWide(T));
        if ((UO->isIncrementDecrementOp() || UO->getOpcode() == UO_Minus) &&
            Unsigned(T) && Listed)
          writeArithmetic("unsigned_wrap",
                          UnaryOperator::getOpcodeStr(UO->getOpcode()), T,
                          UO->getOperatorLoc());
      }
    }
    for (const Stmt *Child : St->children())
      collectArithmetic(Child, LoopCounters);
  }

  const char *passingMode(QualType T) const {
    if (const auto *BT = T->getAs<BorrowType>())
      return BT->getPointeeType().isConstQualified() ? "borrow" : "borrow_mut";
    if (T->isReferenceType())
      return "reference";
    if (T->isPointerType())
      return "raw_pointer";
    if (!T->isDependentType() && T.isTriviallyCopyableType(Ctx))
      return "copy";
    return "move";
  }

  void collectCallees(const Stmt *St,
                      llvm::SetVector<const FunctionDecl *> &Out) const {
    if (!St)
      return;
    const FunctionDecl *Callee = nullptr;
    if (const auto *CE = dyn_cast<CallExpr>(St))
      Callee = CE->getDirectCallee();
    else if (const auto *CCE = dyn_cast<CXXConstructExpr>(St))
      Callee = CCE->getConstructor();
    // An instantiation is reported as its template: that is the generic
    // function to port, and its name doesn't spell out the arguments.
    if (Callee)
      if (const FunctionDecl *Pattern =
              Callee->getTemplateInstantiationPattern())
        Callee = Pattern;
    if (Callee && !Callee->isImplicit() &&
        !SM.isInSystemHeader(Callee->getLocation()))
      Out.insert(Callee->getCanonicalDecl());
    for (const Stmt *Child : St->children())
      collectCallees(Child, Out);
  }

  void writeRecord(const CXXRecordDecl *Canon) {
    const CXXRecordDecl *RD =
        Canon->getDefinition() ? Canon->getDefinition() : Canon;
    J.objectBegin();
    J.attribute("name", RD->getQualifiedNameAsString());
    J.attribute("location", location(RD->getLocation()));
    J.attribute("kind", RD->isChoice()  ? "enum"
                        : RD->isUnion() ? "union"
                                        : "struct");
    Info = nullptr;
    ClassNames = Ctx.getClassLifetimeParams(RD);
    J.attributeBegin("lifetimes");
    J.arrayBegin();
    if (ClassNames)
      for (const IdentifierInfo *II : *ClassNames)
        J.value("'" + II->getName().str());
    J.arrayEnd();
    J.attributeEnd();
    J.attributeBegin("generics");
    J.arrayBegin();
    if (const ClassTemplateDecl *CTD = RD->getDescribedClassTemplate())
      for (const NamedDecl *P : *CTD->getTemplateParameters())
        J.value(P->getName());
    J.arrayEnd();
    J.attributeEnd();
    J.attribute("copy", RD->hasDefinition() && !RD->isDependentType() &&
                            RD->isTriviallyCopyable());
    J.attribute("portable", !hasFindings(Canon));
    writeFindings(Canon);

    // A struct's fields, or an enum's variants and their payloads.
    auto Member = [&](StringRef Name, QualType T) {
      J.objectBegin();
      J.attribute("name", Name);
      if (T.isNull()) {
        J.attribute("type", nullptr);
        J.attribute("rust", nullptr);
      } else {
        SmallVector<LifetimeArg, 4> Args;
        if (!T->isDependentType())
          Ctx.collectLifetimeArgs(T, Args);
        ArrayRef<LifetimeArg> Ref = Args;
        J.attribute("type", T.getAsString(Ctx.getPrintingPolicy()));
        J.attribute("rust", rustType(T.getUnqualifiedType(), Ref));
      }
      J.objectEnd();
    };
    J.attributeBegin(RD->isChoice() ? "variants" : "fields");
    J.arrayBegin();
    if (RD->hasDefinition()) {
      if (RD->isChoice()) {
        for (const Decl *D : RD->decls())
          if (const auto *Alt = dyn_cast<ChoiceAlternativeDecl>(D))
            Member(Alt->getName(),
                   Alt->hasPayload() ? Alt->getPayloadType() : QualType());
      } else {
        for (const FieldDecl *F : RD->fields())
          Member(F->getName(), F->getType());
      }
    }
    J.arrayEnd();
    J.attributeEnd();
    J.objectEnd();
  }

  void writeGlobal(const VarDecl *VD) {
    J.objectBegin();
    J.attribute("name", VD->getQualifiedNameAsString());
    J.attribute("location", location(VD->getLocation()));
    J.attribute("portable", !hasFindings(VD));
    writeFindings(VD);
    J.objectEnd();
  }

  void write() {
    J.objectBegin();
    J.attribute("version", 1);
    J.attributeBegin("functions");
    J.arrayBegin();
    for (const FunctionDecl *FD : Checker.Functions)
      writeFunction(FD);
    J.arrayEnd();
    J.attributeEnd();
    J.attributeBegin("types");
    J.arrayBegin();
    for (const CXXRecordDecl *RD : Checker.Records)
      writeRecord(RD);
    J.arrayEnd();
    J.attributeEnd();
    J.attributeBegin("globals");
    J.arrayBegin();
    for (const VarDecl *VD : Checker.Globals)
      writeGlobal(VD);
    J.arrayEnd();
    J.attributeEnd();
    J.objectEnd();
  }
};
} // namespace

void Sema::CheckSafeCxxRustPortability() {
  bool Diagnose =
      !Diags.isIgnored(diag::warn_safecxx_not_rust_portable, SourceLocation());
  const std::string &ReportPath = getLangOpts().SafeCxxPortReport;
  if (!Diagnose && ReportPath.empty())
    return;
  // Only this translation unit's own declarations; those loaded from a
  // precompiled header or module were checked when it was built.
  RustPortabilityChecker Checker(*this, Diagnose, !ReportPath.empty());
  for (Decl *D : Context.getTranslationUnitDecl()->noload_decls())
    Checker.TraverseDecl(D);
  if (ReportPath.empty())
    return;

  std::error_code EC;
  llvm::raw_fd_ostream OS(ReportPath, EC, llvm::sys::fs::OF_Text);
  if (EC) {
    Diag(SourceLocation(), diag::err_cannot_open_file)
        << ReportPath << EC.message();
    return;
  }
  llvm::json::OStream J(OS, /*IndentSize=*/2);
  PortReportWriter(*this, Checker, J).write();
  OS << "\n";
}
