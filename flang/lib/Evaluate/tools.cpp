//===-- lib/Evaluate/tools.cpp --------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "flang/Evaluate/tools.h"
#include "flang/Common/idioms.h"
#include "flang/Common/type-kinds.h"
#include "flang/Evaluate/characteristics.h"
#include "flang/Evaluate/rewrite.h"
#include "flang/Evaluate/traverse.h"
#include "flang/Parser/message.h"
#include "flang/Semantics/tools.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSwitch.h"
#include <algorithm>
#include <set>
#include <variant>

using namespace Fortran::parser::literals;

namespace Fortran::evaluate {

// Can x*(a,b) be represented as (x*a,x*b)?  This code duplication
// of the subexpression "x" cannot (yet?) be reliably undone by
// common subexpression elimination in lowering, so it's disabled
// here for now to avoid the risk of potential duplication of
// expensive subexpressions (e.g., large array expressions, references
// to expensive functions) in generate code.
static constexpr bool allowOperandDuplication{false};

std::optional<Expr<SomeType>> AsGenericExpr(DataRef &&ref) {
  if (auto dyType{DynamicType::From(ref.GetLastSymbol())}) {
    return TypedWrapper<Designator, DataRef>(*dyType, std::move(ref));
  } else {
    return std::nullopt;
  }
}

std::optional<Expr<SomeType>> AsGenericExpr(const Symbol &symbol) {
  return AsGenericExpr(DataRef{symbol});
}

Expr<SomeType> Parenthesize(Expr<SomeType> &&expr) {
  return common::visit(
      [&](auto &&x) {
        using T = std::decay_t<decltype(x)>;
        if constexpr (common::HasMember<T, TypelessExpression>) {
          return expr; // no parentheses around typeless
        } else {
          return AsGenericExpr(Parentheses<ResultType<T>>{std::move(x)});
        }
      },
      std::move(expr.u));
}

std::optional<DataRef> ExtractDataRef(
    const ActualArgument &arg, bool intoSubstring, bool intoComplexPart) {
  if (const Symbol *assumedType{arg.GetAssumedTypeDummy()}) {
    return DataRef{*assumedType};
  } else {
    return ExtractDataRef(arg.UnwrapExpr(), intoSubstring, intoComplexPart);
  }
}

std::optional<DataRef> ExtractSubstringBase(const Substring &substring) {
  return common::visit(
      common::visitors{
          [&](const DataRef &x) -> std::optional<DataRef> { return x; },
          [&](const StaticDataObject::Pointer &) -> std::optional<DataRef> {
            return std::nullopt;
          },
      },
      substring.parent());
}

// IsVariable()

auto IsVariableHelper::operator()(const Symbol &symbol) const -> Result {
  // ASSOCIATE(x => expr) -- x counts as a variable, but undefinable
  const Symbol &ultimate{symbol.GetUltimate()};
  return !IsNamedConstant(ultimate) &&
      (ultimate.has<semantics::ObjectEntityDetails>() ||
          (ultimate.has<semantics::EntityDetails>() &&
              ultimate.attrs().test(semantics::Attr::TARGET)) ||
          ultimate.has<semantics::AssocEntityDetails>());
}
auto IsVariableHelper::operator()(const Component &x) const -> Result {
  const Symbol &comp{x.GetLastSymbol()};
  return (*this)(comp) && (IsPointer(comp) || (*this)(x.base()));
}
auto IsVariableHelper::operator()(const ArrayRef &x) const -> Result {
  return (*this)(x.base());
}
auto IsVariableHelper::operator()(const Substring &x) const -> Result {
  return (*this)(x.GetBaseObject());
}
auto IsVariableHelper::operator()(const ProcedureDesignator &x) const
    -> Result {
  if (const Symbol * symbol{x.GetSymbol()}) {
    const Symbol *result{FindFunctionResult(*symbol)};
    return result && IsPointer(*result) && !IsProcedurePointer(*result);
  }
  return false;
}

// Conversions of COMPLEX component expressions to REAL.
ConvertRealOperandsResult ConvertRealOperands(
    parser::ContextualMessages &messages, Expr<SomeType> &&x,
    Expr<SomeType> &&y, int defaultRealKind) {
  return common::visit(
      common::visitors{
          [&](Expr<Type<TypeCategory::Integer>> &&ix,
              Expr<Type<TypeCategory::Integer>> &&iy)
              -> ConvertRealOperandsResult {
            // Can happen in a CMPLX() constructor.  Per F'2018,
            // both integer operands are converted to default REAL.
            return {AsSameKindExprs<TypeCategory::Real>(
                ConvertToKind<TypeCategory::Real>(
                    defaultRealKind, std::move(ix)),
                ConvertToKind<TypeCategory::Real>(
                    defaultRealKind, std::move(iy)))};
          },
          [&](Expr<Type<TypeCategory::Integer>> &&ix,
              Expr<Type<TypeCategory::Unsigned>> &&iy)
              -> ConvertRealOperandsResult {
            return {AsSameKindExprs<TypeCategory::Real>(
                ConvertToKind<TypeCategory::Real>(
                    defaultRealKind, std::move(ix)),
                ConvertToKind<TypeCategory::Real>(
                    defaultRealKind, std::move(iy)))};
          },
          [&](Expr<Type<TypeCategory::Unsigned>> &&ix,
              Expr<Type<TypeCategory::Integer>> &&iy)
              -> ConvertRealOperandsResult {
            return {AsSameKindExprs<TypeCategory::Real>(
                ConvertToKind<TypeCategory::Real>(
                    defaultRealKind, std::move(ix)),
                ConvertToKind<TypeCategory::Real>(
                    defaultRealKind, std::move(iy)))};
          },
          [&](Expr<Type<TypeCategory::Unsigned>> &&ix,
              Expr<Type<TypeCategory::Unsigned>> &&iy)
              -> ConvertRealOperandsResult {
            return {AsSameKindExprs<TypeCategory::Real>(
                ConvertToKind<TypeCategory::Real>(
                    defaultRealKind, std::move(ix)),
                ConvertToKind<TypeCategory::Real>(
                    defaultRealKind, std::move(iy)))};
          },
          [&](Expr<Type<TypeCategory::Integer>> &&ix,
              Expr<Type<TypeCategory::Real>> &&ry)
              -> ConvertRealOperandsResult {
            return {AsSameKindExprs<TypeCategory::Real>(
                ConvertTo(ry, std::move(ix)), std::move(ry))};
          },
          [&](Expr<Type<TypeCategory::Unsigned>> &&ix,
              Expr<Type<TypeCategory::Real>> &&ry)
              -> ConvertRealOperandsResult {
            return {AsSameKindExprs<TypeCategory::Real>(
                ConvertTo(ry, std::move(ix)), std::move(ry))};
          },
          [&](Expr<Type<TypeCategory::Real>> &&rx,
              Expr<Type<TypeCategory::Integer>> &&iy)
              -> ConvertRealOperandsResult {
            return {AsSameKindExprs<TypeCategory::Real>(
                std::move(rx), ConvertTo(rx, std::move(iy)))};
          },
          [&](Expr<Type<TypeCategory::Real>> &&rx,
              Expr<Type<TypeCategory::Unsigned>> &&iy)
              -> ConvertRealOperandsResult {
            return {AsSameKindExprs<TypeCategory::Real>(
                std::move(rx), ConvertTo(rx, std::move(iy)))};
          },
          [&](Expr<Type<TypeCategory::Real>> &&rx,
              Expr<Type<TypeCategory::Real>> &&ry)
              -> ConvertRealOperandsResult {
            return {AsSameKindExprs<TypeCategory::Real>(
                std::move(rx), std::move(ry))};
          },
          [&](Expr<Type<TypeCategory::Integer>> &&ix,
              BOZLiteralConstant &&by) -> ConvertRealOperandsResult {
            return {AsSameKindExprs<TypeCategory::Real>(
                ConvertToKind<TypeCategory::Real>(
                    defaultRealKind, std::move(ix)),
                ConvertToKind<TypeCategory::Real>(
                    defaultRealKind, std::move(by)))};
          },
          [&](Expr<Type<TypeCategory::Unsigned>> &&ix,
              BOZLiteralConstant &&by) -> ConvertRealOperandsResult {
            return {AsSameKindExprs<TypeCategory::Real>(
                ConvertToKind<TypeCategory::Real>(
                    defaultRealKind, std::move(ix)),
                ConvertToKind<TypeCategory::Real>(
                    defaultRealKind, std::move(by)))};
          },
          [&](BOZLiteralConstant &&bx, Expr<Type<TypeCategory::Integer>> &&iy)
              -> ConvertRealOperandsResult {
            return {AsSameKindExprs<TypeCategory::Real>(
                ConvertToKind<TypeCategory::Real>(
                    defaultRealKind, std::move(bx)),
                ConvertToKind<TypeCategory::Real>(
                    defaultRealKind, std::move(iy)))};
          },
          [&](BOZLiteralConstant &&bx, Expr<Type<TypeCategory::Unsigned>> &&iy)
              -> ConvertRealOperandsResult {
            return {AsSameKindExprs<TypeCategory::Real>(
                ConvertToKind<TypeCategory::Real>(
                    defaultRealKind, std::move(bx)),
                ConvertToKind<TypeCategory::Real>(
                    defaultRealKind, std::move(iy)))};
          },
          [&](Expr<Type<TypeCategory::Real>> &&rx,
              BOZLiteralConstant &&by) -> ConvertRealOperandsResult {
            return {AsSameKindExprs<TypeCategory::Real>(
                std::move(rx), ConvertTo(rx, std::move(by)))};
          },
          [&](BOZLiteralConstant &&bx, Expr<Type<TypeCategory::Real>> &&ry)
              -> ConvertRealOperandsResult {
            return {AsSameKindExprs<TypeCategory::Real>(
                ConvertTo(ry, std::move(bx)), std::move(ry))};
          },
          [&](BOZLiteralConstant &&,
              BOZLiteralConstant &&) -> ConvertRealOperandsResult {
            messages.Say("operands cannot both be BOZ"_err_en_US);
            return std::nullopt;
          },
          [&](auto &&, auto &&) -> ConvertRealOperandsResult { // C718
            messages.Say(
                "operands must be INTEGER, UNSIGNED, REAL, or BOZ"_err_en_US);
            return std::nullopt;
          },
      },
      std::move(x.u), std::move(y.u));
}

// Helpers for NumericOperation and its subroutines below.
static std::optional<Expr<SomeType>> NoExpr() { return std::nullopt; }

template <TypeCategory CAT>
std::optional<Expr<SomeType>> Package(Expr<Type<CAT>> &&catExpr) {
  return {AsGenericExpr(std::move(catExpr))};
}
template <TypeCategory CAT>
std::optional<Expr<SomeType>> Package(
    std::optional<Expr<Type<CAT>>> &&catExpr) {
  if (catExpr) {
    return {AsGenericExpr(std::move(*catExpr))};
  } else {
    return std::nullopt;
  }
}

// Mixed REAL+INTEGER operations.  REAL**INTEGER is a special case that
// does not require conversion of the exponent expression.
template <template <typename> class OPR>
std::optional<Expr<SomeType>> MixedRealLeft(Expr<Type<TypeCategory::Real>> &&rx,
    Expr<Type<TypeCategory::Integer>> &&iy) {
  using resultType = Type<TypeCategory::Real>;
  const int resultKind{rx.kind()};
  if constexpr (std::is_same_v<OPR<resultType>, Power<resultType>>) {
    return Package(AsCategoryExpr(
        RealToIntPower<resultType>{resultKind, std::move(rx), std::move(iy)}));
  }
  // G++ 8.1.0 emits bogus warnings about missing return statements if
  // this statement is wrapped in an "else", as it should be.
  return Package(AsCategoryExpr(OPR<resultType>{resultKind, std::move(rx),
      ConvertToType<resultType>(resultKind, std::move(iy))}));
}

static Expr<Type<TypeCategory::Complex>> MakeComplex(
    Expr<Type<TypeCategory::Real>> &&re, Expr<Type<TypeCategory::Real>> &&im) {
  return AsCategoryExpr(ComplexConstructor{std::move(re), std::move(im)});
}

std::optional<Expr<Type<TypeCategory::Complex>>> ConstructComplex(
    parser::ContextualMessages &messages, Expr<SomeType> &&real,
    Expr<SomeType> &&imaginary, int defaultRealKind) {
  if (auto converted{ConvertRealOperands(
          messages, std::move(real), std::move(imaginary), defaultRealKind)}) {
    return {common::visit(
        [](auto &&pair) {
          return MakeComplex(std::move(pair[0]), std::move(pair[1]));
        },
        std::move(*converted))};
  }
  return std::nullopt;
}

std::optional<Expr<Type<TypeCategory::Complex>>> ConstructComplex(
    parser::ContextualMessages &messages, std::optional<Expr<SomeType>> &&real,
    std::optional<Expr<SomeType>> &&imaginary, int defaultRealKind) {
  if (auto parts{common::AllPresent(std::move(real), std::move(imaginary))}) {
    return ConstructComplex(messages, std::get<0>(std::move(*parts)),
        std::get<1>(std::move(*parts)), defaultRealKind);
  }
  return std::nullopt;
}

// Extracts the real or imaginary part of the result of a COMPLEX
// expression, when that expression is simple enough to be duplicated.
template <bool GET_IMAGINARY> struct ComplexPartExtractor {
  // NOTE: The code in this class was dead code; a std/common::visit
  // was forgotten such that the overload resolution was looking for a
  // std::variant<...> overload instead of for the runtime content of the
  // std::variant. There was no specialization for std::variant so this fallback
  // overload was matched unconditionally. The intended overloads were broken
  // due to never having been checked by the compiler, because they were never
  // instantiated. As a result, the complex expression is just never considered
  // "simple enough".
  template <typename A>
  static std::optional<Expr<Type<TypeCategory::Real>>> Get(const A &) {
    return std::nullopt;
  }
};

// Convert REAL to COMPLEX of the same kind. Preserving the real operand kind
// and then applying complex operand promotion rules allows the result to have
// the highest precision of REAL and COMPLEX operands as required by Fortran
// 2018 10.9.1.3.
Expr<Type<TypeCategory::Complex>> PromoteRealToComplex(
    Expr<Type<TypeCategory::Real>> &&x) {
  using RT = Type<TypeCategory::Real>;
  int rtKind{x.kind()};
  return AsCategoryExpr(ComplexConstructor{std::move(x),
      AsExpr(Constant<RT>{rtKind, Scalar<RT>::Zero(rtKind), RT{rtKind}})});
}

// Handle mixed COMPLEX+REAL (or INTEGER) operations in a better way
// than just converting the second operand to COMPLEX and performing the
// corresponding COMPLEX+COMPLEX operation.
template <template <typename> class OPR, TypeCategory RCAT>
std::optional<Expr<SomeType>> MixedComplexLeft(
    parser::ContextualMessages &messages,
    const Expr<Type<TypeCategory::Complex>> &zx, const Expr<Type<RCAT>> &iry,
    [[maybe_unused]] int defaultRealKind) {
  if constexpr (RCAT == TypeCategory::Integer &&
      std::is_same_v<OPR<LargestReal>, Power<LargestReal>>) {
    // COMPLEX**INTEGER is a special case that doesn't convert the exponent.
    using Ty = Type<TypeCategory::Complex>;
    return Package(AsCategoryExpr(AsExpr(
        RealToIntPower<Ty>{zx.kind(), common::Clone(zx), common::Clone(iry)})));
  }
  std::optional<Expr<Type<TypeCategory::Real>>> zr{
      ComplexPartExtractor<false>{}.Get(zx)};
  std::optional<Expr<Type<TypeCategory::Real>>> zi{
      ComplexPartExtractor<true>{}.Get(zx)};
  if (!zr || !zi) {
  } else if constexpr (std::is_same_v<OPR<LargestReal>, Add<LargestReal>> ||
      std::is_same_v<OPR<LargestReal>, Subtract<LargestReal>>) {
    // (a,b) + x -> (a+x, b)
    // (a,b) - x -> (a-x, b)
    if (std::optional<Expr<SomeType>> rr{
            NumericOperation<OPR>(messages, AsGenericExpr(std::move(*zr)),
                AsGenericExpr(common::Clone(iry)), defaultRealKind)}) {
      return Package(ConstructComplex(messages, std::move(*rr),
          AsGenericExpr(std::move(*zi)), defaultRealKind));
    }
  } else if constexpr (allowOperandDuplication &&
      (std::is_same_v<OPR<LargestReal>, Multiply<LargestReal>> ||
          std::is_same_v<OPR<LargestReal>, Divide<LargestReal>>)) {
    // (a,b) * x -> (a*x, b*x)
    // (a,b) / x -> (a/x, b/x)
    auto copy{iry};
    auto rr{NumericOperation<OPR>(messages, AsGenericExpr(std::move(*zr)),
        AsGenericExpr(common::Clone(iry)), defaultRealKind)};
    auto ri{NumericOperation<OPR>(messages, AsGenericExpr(std::move(*zi)),
        AsGenericExpr(std::move(copy)), defaultRealKind)};
    if (auto parts{common::AllPresent(std::move(rr), std::move(ri))}) {
      return Package(ConstructComplex(messages, std::get<0>(std::move(*parts)),
          std::get<1>(std::move(*parts)), defaultRealKind));
    }
  }
  return std::nullopt;
}

// Mixed COMPLEX operations with the COMPLEX operand on the right.
//  x + (a,b) -> (x+a, b)
//  x - (a,b) -> (x-a, -b)
//  x * (a,b) -> (x*a, x*b)
//  x / (a,b) -> (x,0) / (a,b)   (and **)
template <template <typename> class OPR, TypeCategory LCAT>
std::optional<Expr<SomeType>> MixedComplexRight(
    parser::ContextualMessages &messages, const Expr<Type<LCAT>> &irx,
    const Expr<Type<TypeCategory::Complex>> &zy,
    [[maybe_unused]] int defaultRealKind) {
  if constexpr (std::is_same_v<OPR<LargestReal>, Add<LargestReal>>) {
    // x + (a,b) -> (a,b) + x -> (a+x, b)
    return MixedComplexLeft<OPR, LCAT>(messages, zy, irx, defaultRealKind);
  } else if constexpr (allowOperandDuplication &&
      std::is_same_v<OPR<LargestReal>, Multiply<LargestReal>>) {
    // x * (a,b) -> (a,b) * x -> (a*x, b*x)
    return MixedComplexLeft<OPR, LCAT>(messages, zy, irx, defaultRealKind);
  } else if constexpr (std::is_same_v<OPR<LargestReal>,
                           Subtract<LargestReal>>) {
    // x - (a,b) -> (x-a, -b)
    std::optional<Expr<Type<TypeCategory::Real>>> zr{
        ComplexPartExtractor<false>{}.Get(zy)};
    std::optional<Expr<Type<TypeCategory::Real>>> zi{
        ComplexPartExtractor<true>{}.Get(zy)};
    if (zr && zi) {
      if (std::optional<Expr<SomeType>> rr{NumericOperation<Subtract>(messages,
              AsGenericExpr(common::Clone(irx)), AsGenericExpr(std::move(*zr)),
              defaultRealKind)}) {
        return Package(ConstructComplex(messages, std::move(*rr),
            AsGenericExpr(-std::move(*zi)), defaultRealKind));
      }
    }
  }
  return std::nullopt;
}

// Promotes REAL(rk) and COMPLEX(zk) operands COMPLEX(max(rk,zk))
// then combine them with an operator.
template <template <typename> class OPR, TypeCategory XCAT, TypeCategory YCAT>
Expr<Type<TypeCategory::Complex>> PromoteMixedComplexReal(
    Expr<Type<XCAT>> &&x, Expr<Type<YCAT>> &&y) {
  static_assert(XCAT == TypeCategory::Complex || YCAT == TypeCategory::Complex);
  static_assert(XCAT == TypeCategory::Real || YCAT == TypeCategory::Real);
  int maxKind{std::max(x.kind(), y.kind())};
  using ZTy = Type<TypeCategory::Complex>;
  return Expr<ZTy>{OPR<ZTy>{maxKind, ConvertToType<ZTy>(maxKind, std::move(x)),
      ConvertToType<ZTy>(maxKind, std::move(y))}};
}

// N.B. When a "typeless" BOZ literal constant appears as one (not both!) of
// the operands to a dyadic operation where one is permitted, it assumes the
// type and kind of the other operand.
template <template <typename> class OPR>
std::optional<Expr<SomeType>> NumericOperation(
    parser::ContextualMessages &messages, Expr<SomeType> &&x,
    Expr<SomeType> &&y, int defaultRealKind) {
  return common::visit(
      common::visitors{
          [](Expr<Type<TypeCategory::Integer>> &&ix,
              Expr<Type<TypeCategory::Integer>> &&iy) {
            return Package(PromoteAndCombine<OPR, TypeCategory::Integer>(
                std::move(ix), std::move(iy)));
          },
          [](Expr<Type<TypeCategory::Real>> &&rx,
              Expr<Type<TypeCategory::Real>> &&ry) {
            return Package(PromoteAndCombine<OPR, TypeCategory::Real>(
                std::move(rx), std::move(ry)));
          },
          [&](Expr<Type<TypeCategory::Unsigned>> &&ix,
              Expr<Type<TypeCategory::Unsigned>> &&iy) {
            return Package(PromoteAndCombine<OPR, TypeCategory::Unsigned>(
                std::move(ix), std::move(iy)));
          },
          // Mixed REAL/INTEGER operations
          [](Expr<Type<TypeCategory::Real>> &&rx,
              Expr<Type<TypeCategory::Integer>> &&iy) {
            return MixedRealLeft<OPR>(std::move(rx), std::move(iy));
          },
          [](Expr<Type<TypeCategory::Integer>> &&ix,
              Expr<Type<TypeCategory::Real>> &&ry) {
            using resultType = Type<TypeCategory::Real>;
            const int resultKind{ry.kind()};
            return Package(AsCategoryExpr(OPR<resultType>{resultKind,
                ConvertToType<resultType>(resultKind, std::move(ix)),
                std::move(ry)}));
          },
          // Homogeneous and mixed COMPLEX operations
          [](Expr<Type<TypeCategory::Complex>> &&zx,
              Expr<Type<TypeCategory::Complex>> &&zy) {
            return Package(PromoteAndCombine<OPR, TypeCategory::Complex>(
                std::move(zx), std::move(zy)));
          },
          [&](Expr<Type<TypeCategory::Complex>> &&zx,
              Expr<Type<TypeCategory::Integer>> &&iy) {
            if (auto result{
                    MixedComplexLeft<OPR>(messages, zx, iy, defaultRealKind)}) {
              return result;
            } else {
              return Package(PromoteAndCombine<OPR, TypeCategory::Complex>(
                  std::move(zx), ConvertTo(zx, std::move(iy))));
            }
          },
          [&](Expr<Type<TypeCategory::Complex>> &&zx,
              Expr<Type<TypeCategory::Real>> &&ry) {
            if (auto result{
                    MixedComplexLeft<OPR>(messages, zx, ry, defaultRealKind)}) {
              return result;
            } else {
              return Package(
                  PromoteMixedComplexReal<OPR>(std::move(zx), std::move(ry)));
            }
          },
          [&](Expr<Type<TypeCategory::Integer>> &&ix,
              Expr<Type<TypeCategory::Complex>> &&zy) {
            if (auto result{MixedComplexRight<OPR>(
                    messages, ix, zy, defaultRealKind)}) {
              return result;
            } else {
              return Package(PromoteAndCombine<OPR, TypeCategory::Complex>(
                  ConvertTo(zy, std::move(ix)), std::move(zy)));
            }
          },
          [&](Expr<Type<TypeCategory::Real>> &&rx,
              Expr<Type<TypeCategory::Complex>> &&zy) {
            if (auto result{MixedComplexRight<OPR>(
                    messages, rx, zy, defaultRealKind)}) {
              return result;
            } else {
              return Package(
                  PromoteMixedComplexReal<OPR>(std::move(rx), std::move(zy)));
            }
          },
          // Operations with one typeless operand
          [&](BOZLiteralConstant &&bx, Expr<Type<TypeCategory::Integer>> &&iy) {
            return NumericOperation<OPR>(messages,
                AsGenericExpr(ConvertTo(iy, std::move(bx))), std::move(y),
                defaultRealKind);
          },
          [&](BOZLiteralConstant &&bx,
              Expr<Type<TypeCategory::Unsigned>> &&iy) {
            return NumericOperation<OPR>(messages,
                AsGenericExpr(ConvertTo(iy, std::move(bx))), std::move(y),
                defaultRealKind);
          },
          [&](BOZLiteralConstant &&bx, Expr<Type<TypeCategory::Real>> &&ry) {
            return NumericOperation<OPR>(messages,
                AsGenericExpr(ConvertTo(ry, std::move(bx))), std::move(y),
                defaultRealKind);
          },
          [&](Expr<Type<TypeCategory::Integer>> &&ix, BOZLiteralConstant &&by) {
            return NumericOperation<OPR>(messages, std::move(x),
                AsGenericExpr(ConvertTo(ix, std::move(by))), defaultRealKind);
          },
          [&](Expr<Type<TypeCategory::Unsigned>> &&ix,
              BOZLiteralConstant &&by) {
            return NumericOperation<OPR>(messages, std::move(x),
                AsGenericExpr(ConvertTo(ix, std::move(by))), defaultRealKind);
          },
          [&](Expr<Type<TypeCategory::Real>> &&rx, BOZLiteralConstant &&by) {
            return NumericOperation<OPR>(messages, std::move(x),
                AsGenericExpr(ConvertTo(rx, std::move(by))), defaultRealKind);
          },
          // Error cases
          [&](Expr<Type<TypeCategory::Unsigned>> &&, auto &&) {
            messages.Say("Both operands must be UNSIGNED"_err_en_US);
            return NoExpr();
          },
          [&](auto &&, Expr<Type<TypeCategory::Unsigned>> &&) {
            messages.Say("Both operands must be UNSIGNED"_err_en_US);
            return NoExpr();
          },
          [&](auto &&, auto &&) {
            messages.Say("non-numeric operands to numeric operation"_err_en_US);
            return NoExpr();
          },
      },
      std::move(x.u), std::move(y.u));
}

template std::optional<Expr<SomeType>> NumericOperation<Power>(
    parser::ContextualMessages &, Expr<SomeType> &&, Expr<SomeType> &&,
    int defaultRealKind);
template std::optional<Expr<SomeType>> NumericOperation<Multiply>(
    parser::ContextualMessages &, Expr<SomeType> &&, Expr<SomeType> &&,
    int defaultRealKind);
template std::optional<Expr<SomeType>> NumericOperation<Divide>(
    parser::ContextualMessages &, Expr<SomeType> &&, Expr<SomeType> &&,
    int defaultRealKind);
template std::optional<Expr<SomeType>> NumericOperation<Add>(
    parser::ContextualMessages &, Expr<SomeType> &&, Expr<SomeType> &&,
    int defaultRealKind);
template std::optional<Expr<SomeType>> NumericOperation<Subtract>(
    parser::ContextualMessages &, Expr<SomeType> &&, Expr<SomeType> &&,
    int defaultRealKind);

std::optional<Expr<SomeType>> Negation(
    parser::ContextualMessages &messages, Expr<SomeType> &&x) {
  return common::visit(
      common::visitors{
          [&](BOZLiteralConstant &&) {
            messages.Say("BOZ literal cannot be negated"_err_en_US);
            return NoExpr();
          },
          [&](NullPointer &&) {
            messages.Say("NULL() cannot be negated"_err_en_US);
            return NoExpr();
          },
          [&](ProcedureDesignator &&) {
            messages.Say("Subroutine cannot be negated"_err_en_US);
            return NoExpr();
          },
          [&](ProcedureRef &&) {
            messages.Say("Pointer to subroutine cannot be negated"_err_en_US);
            return NoExpr();
          },
          [&](Expr<Type<TypeCategory::Integer>> &&x) {
            return Package(-std::move(x));
          },
          [&](Expr<Type<TypeCategory::Real>> &&x) {
            return Package(-std::move(x));
          },
          [&](Expr<Type<TypeCategory::Complex>> &&x) {
            return Package(-std::move(x));
          },
          [&](Expr<Type<TypeCategory::Character>> &&) {
            messages.Say("CHARACTER cannot be negated"_err_en_US);
            return NoExpr();
          },
          [&](Expr<Type<TypeCategory::Logical>> &&) {
            messages.Say("LOGICAL cannot be negated"_err_en_US);
            return NoExpr();
          },
          [&](Expr<Type<TypeCategory::Unsigned>> &&x) {
            return Package(-std::move(x));
          },
          [&](Expr<Type<TypeCategory::Derived>> &&) {
            messages.Say("Operand cannot be negated"_err_en_US);
            return NoExpr();
          },
      },
      std::move(x.u));
}

template <TypeCategory CAT>
Expr<LogicalResult> PromoteAndRelate(
    RelationalOperator opr, Expr<Type<CAT>> &&x, Expr<Type<CAT>> &&y) {
  return common::visit(
      [=](auto &&xy) {
        return PackageRelation(opr, std::move(xy[0]), std::move(xy[1]));
      },
      AsSameKindExprs(std::move(x), std::move(y)));
}

std::optional<Expr<SomeType>> GetEnumerationOrdinal(
    Expr<Type<TypeCategory::Derived>> &expr) {
  if (const auto *derived{GetEnumerationTypeSpec(expr.GetType())}) {
    if (const auto *scope{derived->GetScope()}) {
      auto iter{scope->find(semantics::SourceName{
          semantics::DerivedTypeDetails::ordinalComponentName,
          sizeof(semantics::DerivedTypeDetails::ordinalComponentName) - 1})};
      if (iter != scope->end()) {
        const semantics::Symbol &ordSym{*iter->second};
        if (auto *constant{
                UnwrapConstantValue<Type<TypeCategory::Derived>>(expr)}) {
          if (auto sc{constant->GetScalarValue()}) {
            return sc->Find(ordSym);
          }
        } else if (auto *sc{UnwrapExpr<StructureConstructor>(expr)}) {
          return sc->Find(ordSym);
        }
      }
    }
  }
  return std::nullopt;
}

Expr<SomeType> MakeEnumerationIntCall(
    Expr<Type<TypeCategory::Derived>> &&operand) {
  using IntType = Type<TypeCategory::Integer>;
  const int intKind{4};
  const semantics::DerivedTypeSpec *derived{
      GetDerivedTypeSpec(operand.GetType())};
  CHECK(derived);
  DynamicType enumType{*derived};
  DynamicType intResultType{TypeCategory::Integer, 4};
  characteristics::DummyDataObject ddo{characteristics::TypeAndShape{enumType}};
  ddo.intent = common::Intent::In;
  characteristics::Procedure::Attrs attrs{
      characteristics::Procedure::Attr::Pure,
      characteristics::Procedure::Attr::Simple,
      characteristics::Procedure::Attr::Elemental};
  characteristics::DummyArguments dummies;
  dummies.emplace_back("a"s, std::move(ddo));
  SpecificIntrinsic intSpec{"int"s,
      characteristics::Procedure{characteristics::FunctionResult{intResultType},
          std::move(dummies), attrs}};
  ActualArguments intArgs;
  intArgs.emplace_back(AsGenericExpr(std::move(operand)));
  return AsGenericExpr(Expr<Type<TypeCategory::Integer>>(
      Expr<IntType>(FunctionRef<IntType>{intKind,
          ProcedureDesignator{std::move(intSpec)}, std::move(intArgs)})));
}

std::optional<Expr<LogicalResult>> Relate(parser::ContextualMessages &messages,
    RelationalOperator opr, Expr<SomeType> &&x, Expr<SomeType> &&y) {
  return common::visit(
      common::visitors{
          [=](Expr<Type<TypeCategory::Integer>> &&ix,
              Expr<Type<TypeCategory::Integer>> &&iy)
              -> std::optional<Expr<LogicalResult>> {
            return PromoteAndRelate(opr, std::move(ix), std::move(iy));
          },
          [=](Expr<Type<TypeCategory::Unsigned>> &&ix,
              Expr<Type<TypeCategory::Unsigned>> &&iy)
              -> std::optional<Expr<LogicalResult>> {
            return PromoteAndRelate(opr, std::move(ix), std::move(iy));
          },
          [=](Expr<Type<TypeCategory::Real>> &&rx,
              Expr<Type<TypeCategory::Real>> &&ry)
              -> std::optional<Expr<LogicalResult>> {
            return PromoteAndRelate(opr, std::move(rx), std::move(ry));
          },
          [&](Expr<Type<TypeCategory::Real>> &&rx,
              Expr<Type<TypeCategory::Integer>> &&iy) {
            return Relate(messages, opr, std::move(x),
                AsGenericExpr(ConvertTo(rx, std::move(iy))));
          },
          [&](Expr<Type<TypeCategory::Integer>> &&ix,
              Expr<Type<TypeCategory::Real>> &&ry) {
            return Relate(messages, opr,
                AsGenericExpr(ConvertTo(ry, std::move(ix))), std::move(y));
          },
          [&](Expr<Type<TypeCategory::Complex>> &&zx,
              Expr<Type<TypeCategory::Complex>> &&zy)
              -> std::optional<Expr<LogicalResult>> {
            if (opr == RelationalOperator::EQ ||
                opr == RelationalOperator::NE) {
              return PromoteAndRelate(opr, std::move(zx), std::move(zy));
            } else {
              messages.Say(
                  "COMPLEX data may be compared only for equality"_err_en_US);
              return std::nullopt;
            }
          },
          [&](Expr<Type<TypeCategory::Complex>> &&zx,
              Expr<Type<TypeCategory::Integer>> &&iy) {
            return Relate(messages, opr, std::move(x),
                AsGenericExpr(ConvertTo(zx, std::move(iy))));
          },
          [&](Expr<Type<TypeCategory::Complex>> &&zx,
              Expr<Type<TypeCategory::Real>> &&ry) {
            return Relate(messages, opr, std::move(x),
                AsGenericExpr(ConvertTo(zx, std::move(ry))));
          },
          [&](Expr<Type<TypeCategory::Integer>> &&ix,
              Expr<Type<TypeCategory::Complex>> &&zy) {
            return Relate(messages, opr,
                AsGenericExpr(ConvertTo(zy, std::move(ix))), std::move(y));
          },
          [&](Expr<Type<TypeCategory::Real>> &&rx,
              Expr<Type<TypeCategory::Complex>> &&zy) {
            return Relate(messages, opr,
                AsGenericExpr(ConvertTo(zy, std::move(rx))), std::move(y));
          },
          [&](Expr<Type<TypeCategory::Character>> &&cx,
              Expr<Type<TypeCategory::Character>> &&cy)
              -> std::optional<Expr<LogicalResult>> {
            if (cx.kind() == cy.kind()) {
              return PackageRelation(opr, std::move(cx), std::move(cy));
            } else {
              messages.Say(
                  "CHARACTER operands do not have same KIND"_err_en_US);
              return std::nullopt;
            }
          },
          [&](Expr<Type<TypeCategory::Derived>> &&dx,
              Expr<Type<TypeCategory::Derived>> &&dy)
              -> std::optional<Expr<LogicalResult>> {
            // Enumeration type comparison: extract __ordinal and delegate
            // to integer comparison
            auto xType{dx.GetType()};
            auto yType{dy.GetType()};
            if (xType && yType) {
              const auto *xDerived{GetDerivedTypeSpec(*xType)};
              const auto *yDerived{GetDerivedTypeSpec(*yType)};
              if (xDerived && yDerived && xDerived->IsEnumerationType() &&
                  yDerived->IsEnumerationType() &&
                  &xDerived->typeSymbol() == &yDerived->typeSymbol()) {
                auto xOrd{GetEnumerationOrdinal(dx)};
                auto yOrd{GetEnumerationOrdinal(dy)};
                if (xOrd && yOrd) {
                  return Relate(
                      messages, opr, std::move(*xOrd), std::move(*yOrd));
                }
                // Non-constant operands: compare INT(x) and INT(y).
                return Relate(messages, opr,
                    MakeEnumerationIntCall(std::move(dx)),
                    MakeEnumerationIntCall(std::move(dy)));
              }
            }
            DIE("invalid types for relational operator");
            return std::optional<Expr<LogicalResult>>{};
          },
          // Default case
          [&](auto &&, auto &&) {
            DIE("invalid types for relational operator");
            return std::optional<Expr<LogicalResult>>{};
          },
      },
      std::move(x.u), std::move(y.u));
}

Expr<Type<TypeCategory::Logical>> BinaryLogicalOperation(LogicalOperator opr,
    Expr<Type<TypeCategory::Logical>> &&x,
    Expr<Type<TypeCategory::Logical>> &&y) {
  CHECK(opr != LogicalOperator::Not);
  return common::visit(
      [=](auto &&xy) {
        return AsExpr(
            LogicalOperation{opr, std::move(xy[0]), std::move(xy[1])});
      },
      AsSameKindExprs(std::move(x), std::move(y)));
}

template <TypeCategory TO>
std::optional<Expr<SomeType>> ConvertToNumeric(int kind, Expr<SomeType> &&x) {
  static_assert(common::IsNumericTypeCategory(TO));
  return common::visit(
      [=](auto &&cx) -> std::optional<Expr<SomeType>> {
        using cxType = std::decay_t<decltype(cx)>;
        if constexpr (!common::HasMember<cxType, TypelessExpression>) {
          if constexpr (IsNumericTypeCategory(ResultType<cxType>::category)) {
            return Expr<SomeType>{ConvertToKind<TO>(kind, std::move(cx))};
          }
        }
        return std::nullopt;
      },
      std::move(x.u));
}

std::optional<Expr<SomeType>> ConvertToType(
    const DynamicType &type, Expr<SomeType> &&x) {
  if (type.IsTypelessIntrinsicArgument()) {
    return std::nullopt;
  }
  switch (type.category()) {
  case TypeCategory::Integer:
    if (auto *boz{std::get_if<BOZLiteralConstant>(&x.u)}) {
      // Extension to C7109: allow BOZ literals to appear in integer contexts
      // when the type is unambiguous.
      return Expr<SomeType>{
          ConvertToKind<TypeCategory::Integer>(type.kind(), std::move(*boz))};
    }
    return ConvertToNumeric<TypeCategory::Integer>(type.kind(), std::move(x));
  case TypeCategory::Unsigned:
    if (auto *boz{std::get_if<BOZLiteralConstant>(&x.u)}) {
      return Expr<SomeType>{
          ConvertToKind<TypeCategory::Unsigned>(type.kind(), std::move(*boz))};
    }
    if (auto *cx{UnwrapExpr<Expr<Type<TypeCategory::Unsigned>>>(x)}) {
      return Expr<SomeType>{
          ConvertToKind<TypeCategory::Unsigned>(type.kind(), std::move(*cx))};
    }
    break;
  case TypeCategory::Real:
    if (auto *boz{std::get_if<BOZLiteralConstant>(&x.u)}) {
      return Expr<SomeType>{
          ConvertToKind<TypeCategory::Real>(type.kind(), std::move(*boz))};
    }
    return ConvertToNumeric<TypeCategory::Real>(type.kind(), std::move(x));
  case TypeCategory::Complex:
    return ConvertToNumeric<TypeCategory::Complex>(type.kind(), std::move(x));
  case TypeCategory::Character:
    if (auto *cx{UnwrapExpr<Expr<Type<TypeCategory::Character>>>(x)}) {
      auto converted{
          ConvertToKind<TypeCategory::Character>(type.kind(), std::move(*cx))};
      if (auto length{type.GetCharLength()}) {
        const int characterKind{converted.kind()};
        converted = Expr<Type<TypeCategory::Character>>{
            SetLength{characterKind, std::move(converted), std::move(*length)}};
      }
      return Expr<SomeType>{std::move(converted)};
    }
    break;
  case TypeCategory::Logical:
    if (auto *cx{UnwrapExpr<Expr<Type<TypeCategory::Logical>>>(x)}) {
      return Expr<SomeType>{
          ConvertToKind<TypeCategory::Logical>(type.kind(), std::move(*cx))};
    }
    break;
  case TypeCategory::Derived:
    if (auto fromType{x.GetType()}) {
      if (type.IsTkCompatibleWith(*fromType)) {
        // "x" could be assigned or passed to "type", or appear in a
        // structure constructor as a value for a component with "type"
        return std::move(x);
      }
    }
    break;
  }
  return std::nullopt;
}

std::optional<Expr<SomeType>> ConvertToType(
    const DynamicType &to, std::optional<Expr<SomeType>> &&x) {
  if (x) {
    return ConvertToType(to, std::move(*x));
  } else {
    return std::nullopt;
  }
}

std::optional<Expr<SomeType>> ConvertToType(
    const Symbol &symbol, Expr<SomeType> &&x) {
  if (auto symType{DynamicType::From(symbol)}) {
    return ConvertToType(*symType, std::move(x));
  }
  return std::nullopt;
}

std::optional<Expr<SomeType>> ConvertToType(
    const Symbol &to, std::optional<Expr<SomeType>> &&x) {
  if (x) {
    return ConvertToType(to, std::move(*x));
  } else {
    return std::nullopt;
  }
}

int GetCorank(const ActualArgument &arg) {
  if (const auto *expr{arg.GetArgExpr()}) {
    return GetCorank(*expr);
  }
  return 0;
}

bool IsProcedureDesignator(const Expr<SomeType> &expr) {
  return std::holds_alternative<ProcedureDesignator>(expr.u);
}
bool IsFunctionDesignator(const Expr<SomeType> &expr) {
  const auto *designator{std::get_if<ProcedureDesignator>(&expr.u)};
  return designator && designator->GetType().has_value();
}

bool IsPointer(const Expr<SomeType> &expr) {
  return IsObjectPointer(expr) || IsProcedurePointer(expr);
}

bool IsProcedurePointer(const Expr<SomeType> &expr) {
  if (IsNullProcedurePointer(&expr)) {
    return true;
  } else if (const auto *funcRef{UnwrapProcedureRef(expr)}) {
    if (const Symbol * proc{funcRef->proc().GetSymbol()}) {
      const Symbol *result{FindFunctionResult(*proc)};
      return result && IsProcedurePointer(*result);
    } else {
      return false;
    }
  } else if (const auto *proc{std::get_if<ProcedureDesignator>(&expr.u)}) {
    return IsProcedurePointer(proc->GetSymbol());
  } else {
    return false;
  }
}

bool IsProcedure(const Expr<SomeType> &expr) {
  if (IsProcedureDesignator(expr) || IsProcedurePointer(expr)) {
    return true;
  }
  // Also look through a reference to a function whose result is a
  // procedure, mirroring the function-reference handling in
  // IsProcedurePointer() above. (Matters for expressions produced
  // during error recovery.)
  if (const auto *funcRef{UnwrapProcedureRef(expr)}) {
    if (const Symbol *proc{funcRef->proc().GetSymbol()}) {
      if (const Symbol *result{FindFunctionResult(*proc)}) {
        return IsProcedure(*result);
      }
    }
  }
  return false;
}

bool IsProcedurePointerTarget(const Expr<SomeType> &expr) {
  return common::visit(common::visitors{
                           [](const NullPointer &) { return true; },
                           [](const ProcedureDesignator &) { return true; },
                           [](const ProcedureRef &) { return true; },
                           [&](const auto &) {
                             const Symbol *last{GetLastSymbol(expr)};
                             return last && IsProcedurePointer(*last);
                           },
                       },
      expr.u);
}

bool IsObjectPointer(const Expr<SomeType> &expr) {
  if (IsNullObjectPointer(&expr)) {
    return true;
  } else if (IsProcedurePointerTarget(expr)) {
    return false;
  } else if (const auto *funcRef{UnwrapProcedureRef(expr)}) {
    return IsVariable(*funcRef);
  } else if (const Symbol * symbol{UnwrapWholeSymbolOrComponentDataRef(expr)}) {
    return IsPointer(symbol->GetUltimate());
  } else {
    return false;
  }
}

// IsNullPointer() & variations

template <bool IS_PROC_PTR> struct IsNullPointerHelper {
  template <typename A> bool operator()(const A &) const { return false; }
  bool operator()(const ProcedureRef &call) const {
    if constexpr (IS_PROC_PTR) {
      const auto *intrinsic{call.proc().GetSpecificIntrinsic()};
      return intrinsic &&
          intrinsic->characteristics.value().attrs.test(
              characteristics::Procedure::Attr::NullPointer);
    } else {
      return false;
    }
  }
  template <typename T> bool operator()(const FunctionRef<T> &call) const {
    if constexpr (IS_PROC_PTR) {
      return false;
    } else {
      const auto *intrinsic{call.proc().GetSpecificIntrinsic()};
      return intrinsic &&
          intrinsic->characteristics.value().attrs.test(
              characteristics::Procedure::Attr::NullPointer);
    }
  }
  template <typename T> bool operator()(const Designator<T> &x) const {
    if (const auto *component{std::get_if<Component>(&x.u)}) {
      if (const auto *baseSym{std::get_if<SymbolRef>(&component->base().u)}) {
        const Symbol &base{**baseSym};
        if (const auto *object{
                base.detailsIf<semantics::ObjectEntityDetails>()}) {
          // TODO: nested component and array references
          if (IsNamedConstant(base) && object->init()) {
            if (auto structCons{
                    GetScalarConstantValue<Type<TypeCategory::Derived>>(
                        *object->init())}) {
              auto iter{structCons->values().find(component->GetLastSymbol())};
              if (iter != structCons->values().end()) {
                return (*this)(iter->second.value());
              }
            }
          }
        }
      }
    }
    return false;
  }
  bool operator()(const NullPointer &) const { return true; }
  template <typename T> bool operator()(const Parentheses<T> &x) const {
    return (*this)(x.left());
  }
  template <typename T> bool operator()(const Expr<T> &x) const {
    return common::visit(*this, x.u);
  }
};

bool IsNullObjectPointer(const Expr<SomeType> *expr) {
  return expr && IsNullPointerHelper<false>{}(*expr);
}

bool IsNullProcedurePointer(const Expr<SomeType> *expr) {
  return expr && IsNullPointerHelper<true>{}(*expr);
}

bool IsNullPointer(const Expr<SomeType> *expr) {
  return IsNullObjectPointer(expr) || IsNullProcedurePointer(expr);
}

bool IsBareNullPointer(const Expr<SomeType> *expr) {
  return expr && std::holds_alternative<NullPointer>(expr->u);
}

struct IsNullAllocatableHelper {
  template <typename A> bool operator()(const A &) const { return false; }
  template <typename T> bool operator()(const FunctionRef<T> &call) const {
    const auto *intrinsic{call.proc().GetSpecificIntrinsic()};
    return intrinsic &&
        intrinsic->characteristics.value().attrs.test(
            characteristics::Procedure::Attr::NullAllocatable);
  }
  template <typename T> bool operator()(const Parentheses<T> &x) const {
    return (*this)(x.left());
  }
  template <typename T> bool operator()(const Expr<T> &x) const {
    return common::visit(*this, x.u);
  }
};

bool IsNullAllocatable(const Expr<SomeType> *x) {
  return x && IsNullAllocatableHelper{}(*x);
}

bool IsNullPointerOrAllocatable(const Expr<SomeType> *x) {
  return IsNullPointer(x) || IsNullAllocatable(x);
}

// GetSymbolVector()
const Expr<SomeType> *GetVariableSelector(const Symbol &sym) {
  if (const auto *details{
          sym.GetUltimate().detailsIf<semantics::AssocEntityDetails>()}) {
    if (const auto &expr{details->expr()};
        expr && IsVariable(*expr) && !UnwrapProcedureRef(*expr)) {
      return &*expr;
    }
  }
  return nullptr;
}

auto GetSymbolVectorHelper::operator()(const Symbol &x) const -> Result {
  if (const auto *selector{GetVariableSelector(x)}) {
    return (*this)(*selector);
  }
  return {x.GetUltimate()};
}
auto GetSymbolVectorHelper::operator()(const Component &x) const -> Result {
  Result result{(*this)(x.base())};
  result.emplace_back(x.GetLastSymbol());
  return result;
}
auto GetSymbolVectorHelper::operator()(const ArrayRef &x) const -> Result {
  return GetSymbolVector(x.base());
}
auto GetSymbolVectorHelper::operator()(const CoarrayRef &x) const -> Result {
  return GetSymbolVector(x.base());
}

const Symbol *GetLastTarget(const SymbolVector &symbols) {
  auto end{std::crend(symbols)};
  // N.B. Neither clang nor g++ recognizes "symbols.crbegin()" here.
  auto iter{std::find_if(std::crbegin(symbols), end, [](const Symbol &x) {
    return x.attrs().HasAny(
        {semantics::Attr::POINTER, semantics::Attr::TARGET});
  })};
  return iter == end ? nullptr : &**iter;
}

struct CollectSymbolsHelper
    : public SetTraverse<CollectSymbolsHelper, semantics::UnorderedSymbolSet> {
  using Base = SetTraverse<CollectSymbolsHelper, semantics::UnorderedSymbolSet>;
  CollectSymbolsHelper() : Base{*this} {}
  using Base::operator();
  semantics::UnorderedSymbolSet operator()(const Symbol &symbol) const {
    return {symbol};
  }
};
template <typename A> semantics::UnorderedSymbolSet CollectSymbols(const A &x) {
  return CollectSymbolsHelper{}(x);
}
template semantics::UnorderedSymbolSet CollectSymbols(const Expr<SomeType> &);
template semantics::UnorderedSymbolSet CollectSymbols(
    const Expr<SubscriptInteger> &);
template semantics::UnorderedSymbolSet CollectSymbols(
    const ProcedureDesignator &);
template semantics::UnorderedSymbolSet CollectSymbols(const Assignment &);

struct CollectRankOneBoundProvenanceSymbolsHelper
    : public SetTraverse<CollectRankOneBoundProvenanceSymbolsHelper,
          semantics::UnorderedSymbolSet> {
  using Base = SetTraverse<CollectRankOneBoundProvenanceSymbolsHelper,
      semantics::UnorderedSymbolSet>;
  CollectRankOneBoundProvenanceSymbolsHelper() : Base{*this} {}
  using Base::operator();
  semantics::UnorderedSymbolSet operator()(const RankOneBoundElement &x) const {
    semantics::UnorderedSymbolSet result{(*this)(x.base())};
    if (const auto &array{x.originatingArray()}) {
      for (const Symbol &symbol : CollectSymbolsHelper{}(*array)) {
        result.emplace(symbol);
      }
    }
    return result;
  }
};
template <typename A>
semantics::UnorderedSymbolSet CollectRankOneBoundProvenanceSymbols(const A &x) {
  return CollectRankOneBoundProvenanceSymbolsHelper{}(x);
}
template semantics::UnorderedSymbolSet CollectRankOneBoundProvenanceSymbols(
    const Expr<SomeType> &);
template semantics::UnorderedSymbolSet CollectRankOneBoundProvenanceSymbols(
    const Expr<SubscriptInteger> &);

struct CollectCudaSymbolsHelper : public SetTraverse<CollectCudaSymbolsHelper,
                                      semantics::UnorderedSymbolSet> {
  using Base =
      SetTraverse<CollectCudaSymbolsHelper, semantics::UnorderedSymbolSet>;
  CollectCudaSymbolsHelper() : Base{*this} {}
  using Base::operator();
  semantics::UnorderedSymbolSet operator()(const Symbol &symbol) const {
    return {symbol.GetUltimate()};
  }
  // Overload some of the operator() to filter out the symbols that are not
  // of interest for CUDA data transfer logic.
  semantics::UnorderedSymbolSet operator()(const DescriptorInquiry &) const {
    return {};
  }
  semantics::UnorderedSymbolSet operator()(const Subscript &) const {
    return {};
  }
  semantics::UnorderedSymbolSet operator()(const ProcedureRef &) const {
    return {};
  }
};
template <typename A>
semantics::UnorderedSymbolSet CollectCudaSymbols(const A &x) {
  return CollectCudaSymbolsHelper{}(x);
}
template semantics::UnorderedSymbolSet CollectCudaSymbols(
    const Expr<SomeType> &);
template semantics::UnorderedSymbolSet CollectCudaSymbols(
    const Expr<SubscriptInteger> &);

semantics::UnorderedSymbolSet ExpandCudaAssociations(
    semantics::UnorderedSymbolSet &&symbols) {
  semantics::UnorderedSymbolSet result;
  for (SymbolRef sym : symbols) {
    if (const auto *selector{GetVariableSelector(*sym)}) {
      for (SymbolRef selectorSym :
          ExpandCudaAssociations(CollectCudaSymbols(*selector))) {
        result.insert(selectorSym);
      }
    } else {
      result.insert(sym);
    }
  }
  return result;
}

std::vector<SymbolVector> GetSymbolVectors(const Expr<SomeType> &expr) {
  SymbolVector symbols{GetSymbolVector(expr)};
  std::reverse(symbols.begin(), symbols.end());

  std::vector<SymbolVector> symbolVectors;

  SymbolVector crtSymbols;
  for (const Symbol &sym : symbols) {
    crtSymbols.push_back(sym);
    if (!sym.owner().IsDerivedType()) {
      symbolVectors.push_back(crtSymbols);
      crtSymbols.clear();
    }
  }
  return symbolVectors;
}

// Collect the symbols that are referenced inside the subscripts of an
// expression. CollectCudaSymbols leaves them out because a subscript is not
// the data that a designator designates, but a device symbol in a subscript is
// still a reference to a device object, as in a(idx(1)) where idx is device.
struct CollectCudaSubscriptSymbolsHelper
    : public SetTraverse<CollectCudaSubscriptSymbolsHelper,
          semantics::UnorderedSymbolSet> {
  using Base = SetTraverse<CollectCudaSubscriptSymbolsHelper,
      semantics::UnorderedSymbolSet>;
  CollectCudaSubscriptSymbolsHelper(bool inSubscript = false)
      : Base{*this}, inSubscript_{inSubscript} {}
  using Base::operator();
  semantics::UnorderedSymbolSet operator()(const Symbol &symbol) const {
    if (inSubscript_) {
      return {symbol.GetUltimate()};
    }
    return {};
  }
  semantics::UnorderedSymbolSet operator()(const Subscript &subscript) const {
    return CollectCudaSubscriptSymbolsHelper{true}(subscript.u);
  }
  semantics::UnorderedSymbolSet operator()(const DescriptorInquiry &) const {
    return {};
  }
  semantics::UnorderedSymbolSet operator()(const ProcedureRef &) const {
    return {};
  }

private:
  bool inSubscript_;
};

// Collect the distinct component references of an expression that designate a
// device component. The data attribute of a component hides the one of its
// base, so a component reference is a device object by itself: m(1)%d and
// m(2)%d are two allocations, even though they share the component symbol.
struct CollectCUDADeviceComponentsHelper
    : public AnyTraverse<CollectCUDADeviceComponentsHelper> {
  using Base = AnyTraverse<CollectCUDADeviceComponentsHelper>;
  CollectCUDADeviceComponentsHelper() : Base{*this} {}
  using Base::operator();
  bool operator()(const Component &component) const {
    if (IsCUDADeviceSymbol(component.GetLastSymbol())) {
      if (std::find_if(components.begin(), components.end(),
              [&](const Component *c) { return *c == component; }) ==
          components.end()) {
        components.push_back(&component);
      }
      return false;
    }
    return (*this)(component.base());
  }
  bool operator()(const ProcedureRef &) const { return false; }
  bool operator()(const DescriptorInquiry &) const { return false; }
  mutable std::vector<const Component *> components;
};

// The device objects of an expression: the device components, and the other
// device symbols. A symbol is identified with the base object it is taken from
// so that a(1) and a(2) are the same one.
struct CUDADeviceObjects {
  std::vector<const Component *> components;
  std::set<std::pair<const Symbol *, const Symbol *>> symbols;
};

static CUDADeviceObjects CollectUniqueCUDADeviceObjects(
    const Expr<SomeType> &expr) {
  CUDADeviceObjects objects;
  std::vector<SymbolVector> symbolVectors{evaluate::GetSymbolVectors(expr)};
  semantics::UnorderedSymbolSet cudaSymbols{CollectCudaSymbols(expr)};
  for (const auto &symbolVector : symbolVectors) {
    for (const auto &sym : symbolVector) {
      if (cudaSymbols.find(sym) != cudaSymbols.end()) {
        if (IsCUDADeviceSymbol(*sym)) {
          // Components are handled below, by component reference.
          if (!sym->owner().IsDerivedType()) {
            objects.symbols.emplace(
                &sym->GetUltimate(), &symbolVector.back()->GetUltimate());
          }
          break;
        }
      }
    }
  }
  CollectCUDADeviceComponentsHelper components;
  components(expr);
  objects.components = std::move(components.components);
  for (const Symbol &sym : CollectCudaSubscriptSymbolsHelper{}(expr)) {
    if (IsCUDADeviceSymbol(sym)) {
      objects.symbols.emplace(&sym, &sym);
    }
  }
  return objects;
}

int GetNbOfUniqueCUDADeviceSymbols(const Expr<SomeType> &expr) {
  CUDADeviceObjects objects{CollectUniqueCUDADeviceObjects(expr)};
  return objects.components.size() + objects.symbols.size();
}

int GetNbOfUniqueCUDAManagedOrUnifiedSymbols(const Expr<SomeType> &expr) {
  CUDADeviceObjects objects{CollectUniqueCUDADeviceObjects(expr)};
  int count{0};
  for (const Component *component : objects.components) {
    if (IsCUDAManagedOrUnifiedSymbol(component->GetLastSymbol())) {
      ++count;
    }
  }
  for (const auto &object : objects.symbols) {
    if (IsCUDAManagedOrUnifiedSymbol(*object.first)) {
      ++count;
    }
  }
  return count;
}

std::pair<semantics::UnorderedSymbolSet, semantics::UnorderedSymbolSet>
GetHostAndDeviceSymbols(const Expr<SomeType> &expr) {
  semantics::UnorderedSymbolSet hostSymbols;
  semantics::UnorderedSymbolSet deviceSymbols;
  semantics::UnorderedSymbolSet cudaSymbols{CollectCudaSymbols(expr)};

  SymbolVector symbols{GetSymbolVector(expr)};
  std::reverse(symbols.begin(), symbols.end());
  bool skipNext{false};
  for (const Symbol &sym : symbols) {
    if (cudaSymbols.find(sym) != cudaSymbols.end()) {
      bool isComponent{sym.owner().IsDerivedType()};
      bool skipComponent{false};
      if (!skipNext) {
        if (IsCUDADeviceOnlySymbol(sym)) {
          deviceSymbols.insert(sym);
        } else if (isComponent) {
          skipComponent = true; // Component is not device. Look on the base.
        } else {
          hostSymbols.insert(sym);
        }
      }
      skipNext = isComponent && !skipComponent;
    } else {
      skipNext = false;
    }
  }
  return std::make_pair(hostSymbols, deviceSymbols);
}

bool HasCUDAImplicitTransfer(const Expr<SomeType> &expr) {
  auto [hostSymbols, deviceSymbols] = GetHostAndDeviceSymbols(expr);
  if (deviceSymbols.empty()) {
    return false;
  }
  // Device data used in an operation, even one with no other operand such as
  // a negation or a conversion, is copied to the host to evaluate it there.
  return HasConstant(expr) || !hostSymbols.empty() || !IsVariable(expr);
}

bool HasOnlyCUDAConstntImplicitTransfer(const Expr<SomeType> &expr) {
  auto [hostSymbols, deviceSymbols] = GetHostAndDeviceSymbols(expr);
  for (const Symbol &sym : deviceSymbols) {
    if (const auto *details =
            sym.GetUltimate().detailsIf<semantics::ObjectEntityDetails>()) {
      if (details->cudaDataAttr() &&
          (*details->cudaDataAttr() != common::CUDADataAttr::Constant)) {
        return false;
      }
    }
  }
  return true;
}

bool IsCUDADeviceSymbol(const Symbol &sym) {
  if (const auto *details =
          sym.GetUltimate().detailsIf<semantics::ObjectEntityDetails>()) {
    return details->cudaDataAttr() &&
        *details->cudaDataAttr() != common::CUDADataAttr::Pinned;
  } else if (const auto *details =
                 sym.GetUltimate().detailsIf<semantics::AssocEntityDetails>()) {
    return GetNbOfCUDADeviceSymbols(details->expr()) > 0;
  }
  return false;
}

static std::optional<common::CUDADataAttr> GetDesignatedCUDADataAttr(
    const Symbol &sym) {
  const Symbol &ultimate{sym.GetUltimate()};
  if (const auto *details{
          ultimate.detailsIf<semantics::ObjectEntityDetails>()}) {
    return details->cudaDataAttr();
  }
  if (const auto *selector{GetVariableSelector(ultimate)}) {
    // The attribute of a component prevails over the one of its base.
    SymbolVector symbols{GetSymbolVector(*selector)};
    for (auto it{symbols.rbegin()}; it != symbols.rend(); ++it) {
      if (auto attr{GetDesignatedCUDADataAttr(*it)}) {
        return attr;
      }
      if (!it->get().owner().IsDerivedType()) {
        break;
      }
    }
  }
  return std::nullopt;
}

bool IsCUDADataAttrSymbol(const Symbol &sym, common::CUDADataAttr attr) {
  auto symAttr{GetDesignatedCUDADataAttr(sym)};
  return symAttr && *symAttr == attr;
}

bool IsCUDAImplicitManagedPointer(const Symbol &sym) {
  const Symbol &ultimate{sym.GetUltimate()};
  if (const auto *details{
          ultimate.detailsIf<semantics::ObjectEntityDetails>()}) {
    return ultimate.attrs().test(semantics::Attr::POINTER) &&
        details->cudaDataAttrIsImplicit() &&
        details->cudaDataAttr() == common::CUDADataAttr::Managed;
  }
  if (const auto *selector{GetVariableSelector(ultimate)}) {
    // The symbol the associate name takes its attribute from, as in
    // GetDesignatedCUDADataAttr.
    SymbolVector symbols{GetSymbolVector(*selector)};
    for (auto it{symbols.rbegin()}; it != symbols.rend(); ++it) {
      if (GetDesignatedCUDADataAttr(*it)) {
        return IsCUDAImplicitManagedPointer(*it);
      }
      if (!it->get().owner().IsDerivedType()) {
        break;
      }
    }
  }
  return false;
}

bool IsCUDADeviceOnlySymbol(const Symbol &sym) {
  if (const auto *details =
          sym.GetUltimate().detailsIf<semantics::ObjectEntityDetails>()) {
    return details->cudaDataAttr() &&
        (*details->cudaDataAttr() == common::CUDADataAttr::Device ||
            *details->cudaDataAttr() == common::CUDADataAttr::Constant);
  }
  return false;
}

// HasVectorSubscript()
struct HasVectorSubscriptHelper
    : public AnyTraverse<HasVectorSubscriptHelper, bool,
          /*TraverseAssocEntityDetails=*/false> {
  using Base = AnyTraverse<HasVectorSubscriptHelper, bool, false>;
  HasVectorSubscriptHelper() : Base{*this} {}
  using Base::operator();
  bool operator()(const Subscript &ss) const {
    return !std::holds_alternative<Triplet>(ss.u) && ss.Rank() > 0;
  }
  bool operator()(const ProcedureRef &) const {
    return false; // don't descend into function call arguments
  }
  template <typename T> bool operator()(const ConditionalExpr<T> &) const {
    return false; // not a variable designator
  }
};

bool HasVectorSubscript(const Expr<SomeType> &expr) {
  return HasVectorSubscriptHelper{}(expr);
}

bool HasVectorSubscript(const ActualArgument &actual) {
  auto expr{actual.UnwrapExpr()};
  return expr && HasVectorSubscript(*expr);
}

namespace {

struct HasProcedureRefHelper : public AnyTraverse<HasProcedureRefHelper> {
  using Base = AnyTraverse<HasProcedureRefHelper>;
  HasProcedureRefHelper() : Base{*this} {}
  using Base::operator();
  bool operator()(const ProcedureRef &) const { return true; }
};

struct HasVolatileOrAsynchronousSymbolHelper
    : public AnyTraverse<HasVolatileOrAsynchronousSymbolHelper> {
  using Base = AnyTraverse<HasVolatileOrAsynchronousSymbolHelper>;
  HasVolatileOrAsynchronousSymbolHelper() : Base{*this} {}
  using Base::operator();
  bool operator()(const Symbol &symbol) const {
    const Symbol &ultimate{symbol.GetUltimate()};
    if (ultimate.attrs().HasAny(
            {semantics::Attr::VOLATILE, semantics::Attr::ASYNCHRONOUS}))
      return true;
    if (const auto *assoc{ultimate.detailsIf<semantics::AssocEntityDetails>()})
      return (*this)(assoc->expr());
    return false;
  }
};

} // namespace

bool HasProcedureRef(const Expr<SomeType> &expr) {
  return HasProcedureRefHelper{}(expr);
}

bool HasVolatileOrAsynchronousSymbol(const Expr<SomeType> &expr) {
  return HasVolatileOrAsynchronousSymbolHelper{}(expr);
}

namespace {

template <common::TypeCategory CAT> using Numeric = Type<CAT>;

template <common::TypeCategory CAT> using NumericExpr = Expr<Numeric<CAT>>;

template <common::TypeCategory CAT> struct SignedNumericTerm {
  int kind() const { return expr.kind(); };

  NumericExpr<CAT> expr;
  bool isPositive;
};

template <common::TypeCategory CAT> struct SignedNumericExpr {
  int kind() const { return expr.kind(); };

  NumericExpr<CAT> expr;
  bool isPositive;
};

struct HasConversionHelper : public AnyTraverse<HasConversionHelper> {
  using Base = AnyTraverse<HasConversionHelper>;
  HasConversionHelper() : Base{*this} {}
  using Base::operator();
  // Subscript conversions belong to the array designator and are preserved
  // when reassociating the surrounding numeric expression. In particular,
  // implicit conversions to SubscriptInteger must not inhibit reassociation.
  bool operator()(const Subscript &) const { return false; }
  template <typename TO, common::TypeCategory FROM>
  bool operator()(const Convert<TO, FROM> &) const {
    return true;
  }
};

template <common::TypeCategory CAT>
static void flattenTopLevelAddSubtract(const NumericExpr<CAT> &expr,
    llvm::SmallVectorImpl<SignedNumericTerm<CAT>> &terms,
    bool isPositive = true) {
  // Only flatten Add and Subtract nodes. Every other node, including
  // Parentheses, is one opaque signed term whose tree is preserved.
  if (const auto *add = std::get_if<Add<Numeric<CAT>>>(&expr.u)) {
    flattenTopLevelAddSubtract(add->left(), terms, isPositive);
    flattenTopLevelAddSubtract(add->right(), terms, isPositive);
    return;
  }
  if (const auto *subtract = std::get_if<Subtract<Numeric<CAT>>>(&expr.u)) {
    flattenTopLevelAddSubtract(subtract->left(), terms, isPositive);
    flattenTopLevelAddSubtract(subtract->right(), terms, !isPositive);
    return;
  }
  terms.push_back(SignedNumericTerm<CAT>{expr, isPositive});
}

template <common::TypeCategory CAT>
static SignedNumericExpr<CAT> buildRightAssociatedSignedFold(
    llvm::MutableArrayRef<SignedNumericTerm<CAT>> terms) {
  assert(!terms.empty() && "cannot build empty signed fold");
  const int kind{terms.front().kind()};
  const bool isPositive{terms.front().isPositive};
  NumericExpr<CAT> result{std::move(terms.back().expr)};
  for (std::size_t i{terms.size() - 1}; i > 0; --i) {
    SignedNumericTerm<CAT> &term{terms[i - 1]};
    const bool useAdd{term.isPositive == terms[i].isPositive};
    if (useAdd)
      result = NumericExpr<CAT>{
          Add<Numeric<CAT>>{kind, std::move(term.expr), std::move(result)}};
    else
      result = NumericExpr<CAT>{Subtract<Numeric<CAT>>{
          kind, std::move(term.expr), std::move(result)}};
  }
  return SignedNumericExpr<CAT>{std::move(result), isPositive};
}

template <common::TypeCategory CAT>
static SignedNumericExpr<CAT> buildSignedAdd(
    SignedNumericExpr<CAT> left, SignedNumericExpr<CAT> right) {
  CHECK(left.kind() == right.kind());
  const int kind{left.kind()};
  if (left.isPositive == right.isPositive) {
    return SignedNumericExpr<CAT>{
        NumericExpr<CAT>{Add<Numeric<CAT>>{
            kind, std::move(left.expr), std::move(right.expr)}},
        left.isPositive};
  }
  if (left.isPositive) {
    return SignedNumericExpr<CAT>{
        NumericExpr<CAT>{Subtract<Numeric<CAT>>{
            kind, std::move(left.expr), std::move(right.expr)}},
        true};
  }
  // Prefer Y-X to introducing a unary negation for -X+Y.
  return SignedNumericExpr<CAT>{
      NumericExpr<CAT>{Subtract<Numeric<CAT>>{
          kind, std::move(right.expr), std::move(left.expr)}},
      true};
}

template <common::TypeCategory CAT>
static std::optional<NumericExpr<CAT>> tryBuildSplitSumExpressionTree(
    const NumericExpr<CAT> &expr) {
  const int kind{expr.kind()};
  if (const auto *convert = std::get_if<Convert<Numeric<CAT>, CAT>>(&expr.u)) {
    std::optional<NumericExpr<CAT>> rewritten =
        tryBuildSplitSumExpressionTree(convert->left());
    if (!rewritten)
      return std::nullopt;
    return NumericExpr<CAT>{
        Convert<Numeric<CAT>, CAT>{kind, std::move(*rewritten)}};
  }

  // Only a conversion around the complete expression is supported. Keep
  // conversions embedded in a mixed-kind tree attached to their original
  // operations until those cases have their own correctness coverage.
  if (HasConversionHelper{}(expr))
    return std::nullopt;

  if (!std::get_if<Add<Numeric<CAT>>>(&expr.u) &&
      !std::get_if<Subtract<Numeric<CAT>>>(&expr.u))
    return std::nullopt;

  llvm::SmallVector<SignedNumericTerm<CAT>, 8> terms;
  flattenTopLevelAddSubtract(expr, terms);
  if (terms.size() <= 2)
    return std::nullopt;

  llvm::MutableArrayRef<SignedNumericTerm<CAT>> head{terms.data(), 2};
  llvm::MutableArrayRef<SignedNumericTerm<CAT>> tail{
      terms.data() + 2, terms.size() - 2};
  SignedNumericExpr<CAT> headExpr = buildRightAssociatedSignedFold(head);
  SignedNumericExpr<CAT> tailExpr = buildRightAssociatedSignedFold(tail);
  SignedNumericExpr<CAT> result =
      buildSignedAdd(std::move(headExpr), std::move(tailExpr));
  assert(result.isPositive &&
      "the first flattened term and therefore the split sum are positive");
  return std::move(result.expr);
}

template <typename> struct IsExpr : std::false_type {};
template <typename T> struct IsExpr<Expr<T>> : std::true_type {};

template <typename> struct IsFunctionRef : std::false_type {};
template <typename T> struct IsFunctionRef<FunctionRef<T>> : std::true_type {};

template <typename> struct IsConditionalExpr : std::false_type {};
template <typename T>
struct IsConditionalExpr<ConditionalExpr<T>> : std::true_type {};

class SplitSumExpressionTreeRewriter {
public:
  std::optional<Expr<SomeType>> Rewrite(const Expr<SomeType> &expr) {
    Expr<SomeType> rewritten{rewriteExpr(Expr<SomeType>{expr})};
    if (changed_)
      return rewritten;
    return std::nullopt;
  }

private:
  template <typename T>
  static std::optional<Expr<T>> tryRewriteCurrent(const Expr<T> &) {
    return std::nullopt;
  }

  template <common::TypeCategory CAT>
  static std::optional<NumericExpr<CAT>> tryRewriteCurrent(
      const NumericExpr<CAT> &expr) {
    if constexpr (CAT == common::TypeCategory::Real ||
        CAT == common::TypeCategory::Complex)
      return tryBuildSplitSumExpressionTree(expr);
    return std::nullopt;
  }

  template <typename D, std::size_t... Is>
  D rewriteOperation(D &&op, std::index_sequence<Is...>) {
    const int kind{op.kind()};
    return D{kind, rewriteExpr(std::move(op.template operand<Is>()))...};
  }

  template <typename T, std::size_t... Is>
  Extremum<T> rewriteOperation(Extremum<T> &&op, std::index_sequence<Is...>) {
    return Extremum<T>{
        op.ordering, rewriteExpr(std::move(op.template operand<Is>()))...};
  }

  template <std::size_t... Is>
  ComplexComponent rewriteOperation(
      ComplexComponent &&op, std::index_sequence<Is...>) {
    return ComplexComponent{op.isImaginaryPart,
        rewriteExpr(std::move(op.template operand<Is>()))...};
  }

  template <std::size_t... Is>
  LogicalOperation rewriteOperation(
      LogicalOperation &&op, std::index_sequence<Is...>) {
    return LogicalOperation{op.logicalOperator,
        rewriteExpr(std::move(op.template operand<Is>()))...};
  }

  template <typename T, std::size_t... Is>
  Relational<T> rewriteOperation(
      Relational<T> &&op, std::index_sequence<Is...>) {
    return Relational<T>{
        op.opr, rewriteExpr(std::move(op.template operand<Is>()))...};
  }

  Relational<SomeType> rewriteRelational(Relational<SomeType> &&relational) {
    return common::visit(
        [&](auto &&typed) -> Relational<SomeType> {
          using RelationalType = std::decay_t<decltype(typed)>;
          return Relational<SomeType>{rewriteOperation(std::move(typed),
              std::make_index_sequence<RelationalType::operands>{})};
        },
        std::move(relational.u));
  }

  template <typename T>
  ConditionalExpr<T> rewriteConditional(ConditionalExpr<T> &&conditional) {
    return ConditionalExpr<T>{rewriteExpr(std::move(conditional.condition())),
        rewriteExpr(std::move(conditional.thenValue())),
        rewriteExpr(std::move(conditional.elseValue()))};
  }

  template <typename T> FunctionRef<T> rewriteFunction(FunctionRef<T> &&ref) {
    if (!ref.proc().IsPure())
      return std::move(ref);
    for (std::optional<ActualArgument> &maybeArg : ref.arguments()) {
      if (maybeArg)
        if (Expr<SomeType> * argExpr{maybeArg->UnwrapExpr()})
          *argExpr = rewriteExpr(std::move(*argExpr));
    }
    return std::move(ref);
  }

  template <typename T> Expr<T> rewriteExpr(Expr<T> &&expr) {
    if (std::optional<Expr<T>> rewritten{tryRewriteCurrent(expr)}) {
      changed_ = true;
      return std::move(*rewritten);
    }
    return common::visit(
        [&](auto &&node) -> Expr<T> {
          using Node = std::decay_t<decltype(node)>;
          if constexpr (IsExpr<Node>::value) {
            return Expr<T>{rewriteExpr(std::move(node))};
          } else if constexpr (IsFunctionRef<Node>::value) {
            return Expr<T>{rewriteFunction(std::move(node))};
          } else if constexpr (IsConditionalExpr<Node>::value) {
            return Expr<T>{rewriteConditional(std::move(node))};
          } else if constexpr (std::is_same_v<Node, Relational<SomeType>>) {
            return Expr<T>{rewriteRelational(std::move(node))};
          } else if constexpr (rewrite::is_operation_v<Node>) {
            if constexpr (std::is_same_v<Node, Parentheses<T>>)
              return Expr<T>{std::move(node)};
            else
              return Expr<T>{rewriteOperation(
                  std::move(node), std::make_index_sequence<Node::operands>{})};
          } else {
            return Expr<T>{std::move(node)};
          }
        },
        std::move(expr.u));
  }

  bool changed_{false};
};

} // namespace

bool CanBuildSplitSumExpressionTree(FoldingContext &context,
    const Expr<SomeType> &lhs, const Expr<SomeType> &rhs) {
  return rhs.Rank() == 0 && lhs.Rank() == 0 && !HasVectorSubscript(rhs) &&
      !HasVectorSubscript(lhs) && !FindImpureCall(context, rhs) &&
      !HasProcedureRef(lhs) && !HasVolatileOrAsynchronousSymbol(rhs) &&
      !HasVolatileOrAsynchronousSymbol(lhs);
}

std::optional<Expr<SomeType>> TryBuildSplitSumExpressionTrees(
    const Expr<SomeType> &expr) {
  return SplitSumExpressionTreeRewriter{}.Rewrite(expr);
}

bool IsArraySection(const Expr<SomeType> &expr) {
  return expr.Rank() > 0 && IsVariable(expr) && !UnwrapWholeSymbolDataRef(expr);
}

// HasConstant()
struct HasConstantHelper : public AnyTraverse<HasConstantHelper, bool,
                               /*TraverseAssocEntityDetails=*/false> {
  using Base = AnyTraverse<HasConstantHelper, bool, false>;
  HasConstantHelper() : Base{*this} {}
  using Base::operator();
  template <typename T> bool operator()(const Constant<T> &) const {
    return true;
  }
  // Only look for constant not in subscript.
  bool operator()(const Subscript &) const { return false; }
};

bool HasConstant(const Expr<SomeType> &expr) {
  return HasConstantHelper{}(expr);
}

// HasStructureComponent()
struct HasStructureComponentHelper
    : public AnyTraverse<HasStructureComponentHelper, bool, false> {
  using Base = AnyTraverse<HasStructureComponentHelper, bool, false>;
  HasStructureComponentHelper() : Base(*this) {}
  using Base::operator();

  bool operator()(const Component &) const { return true; }
};

bool HasStructureComponent(const Expr<SomeType> &expr) {
  return HasStructureComponentHelper{}(expr);
}

parser::Message *AttachDeclaration(
    parser::Message &message, const Symbol &symbol) {
  const Symbol *unhosted{&symbol};
  while (
      const auto *assoc{unhosted->detailsIf<semantics::HostAssocDetails>()}) {
    unhosted = &assoc->symbol();
  }
  if (const auto *use{symbol.detailsIf<semantics::UseDetails>()}) {
    message.Attach(use->location(),
        "'%s' is USE-associated with '%s' in module '%s'"_en_US, symbol.name(),
        unhosted->name(), GetUsedModule(*use).name());
  } else if (const auto *common{
                 unhosted->detailsIf<semantics::CommonBlockDetails>()}) {
    parser::CharBlock at{unhosted->name()};
    if (at.empty()) { // blank COMMON, with or without //
      at = common->sourceLocation();
    }
    if (!at.empty()) {
      message.Attach(at, "Declaration of /%s/"_en_US, unhosted->name());
    }
  } else {
    message.Attach(
        unhosted->name(), "Declaration of '%s'"_en_US, unhosted->name());
  }
  if (const auto *binding{
          unhosted->detailsIf<semantics::ProcBindingDetails>()}) {
    if (!symbol.attrs().test(semantics::Attr::DEFERRED) &&
        binding->symbol().name() != symbol.name()) {
      message.Attach(binding->symbol().name(),
          "Procedure '%s' of type '%s' is bound to '%s'"_en_US, symbol.name(),
          symbol.owner().GetName().value(), binding->symbol().name());
    }
  }
  return &message;
}

parser::Message *AttachDeclaration(
    parser::Message *message, const Symbol &symbol) {
  return message ? AttachDeclaration(*message, symbol) : nullptr;
}

class FindImpureCallHelper
    : public AnyTraverse<FindImpureCallHelper, std::optional<std::string>,
          /*TraverseAssocEntityDetails=*/false> {
  using Result = std::optional<std::string>;
  using Base = AnyTraverse<FindImpureCallHelper, Result, false>;

public:
  explicit FindImpureCallHelper(FoldingContext &c) : Base{*this}, context_{c} {}
  using Base::operator();
  Result operator()(const ProcedureRef &call) const {
    if (auto chars{characteristics::Procedure::Characterize(
            call.proc(), context_, /*emitError=*/false)}) {
      if (chars->attrs.test(characteristics::Procedure::Attr::Pure)) {
        return (*this)(call.arguments());
      }
    }
    return call.proc().GetName();
  }

private:
  FoldingContext &context_;
};

std::optional<std::string> FindImpureCall(
    FoldingContext &context, const Expr<SomeType> &expr) {
  return FindImpureCallHelper{context}(expr);
}
std::optional<std::string> FindImpureCall(
    FoldingContext &context, const ProcedureRef &proc) {
  return FindImpureCallHelper{context}(proc);
}

// Common handling for procedure pointer compatibility of left- and right-hand
// sides.  Returns nullopt if they're compatible.  Otherwise, it returns a
// message that needs to be augmented by the names of the left and right sides
// and the content of the "whyNotCompatible" string.
std::optional<parser::MessageFixedText> CheckProcCompatibility(bool isCall,
    const std::optional<characteristics::Procedure> &lhsProcedure,
    const characteristics::Procedure *rhsProcedure,
    const SpecificIntrinsic *specificIntrinsic, std::string &whyNotCompatible,
    std::optional<std::string> &warning, bool ignoreImplicitVsExplicit) {
  std::optional<parser::MessageFixedText> msg;
  if (!lhsProcedure) {
    msg = "In assignment to object %s, the target '%s' is a procedure"
          " designator"_err_en_US;
  } else if (!rhsProcedure) {
    msg = "In assignment to procedure %s, the characteristics of the target"
          " procedure '%s' could not be determined"_err_en_US;
  } else if (!isCall && lhsProcedure->functionResult &&
      rhsProcedure->functionResult &&
      !lhsProcedure->functionResult->IsCompatibleWith(
          *rhsProcedure->functionResult, &whyNotCompatible)) {
    msg =
        "Function %s associated with incompatible function designator '%s': %s"_err_en_US;
  } else if (lhsProcedure->IsCompatibleWith(*rhsProcedure,
                 ignoreImplicitVsExplicit, &whyNotCompatible, specificIntrinsic,
                 &warning)) {
    // OK
  } else if (isCall) {
    msg = "Procedure %s associated with result of reference to function '%s'"
          " that is an incompatible procedure pointer: %s"_err_en_US;
  } else if (lhsProcedure->IsPure() && !rhsProcedure->IsPure()) {
    msg = "PURE procedure %s may not be associated with non-PURE"
          " procedure designator '%s'"_err_en_US;
  } else if (lhsProcedure->IsFunction() && rhsProcedure->IsSubroutine()) {
    msg = "Function %s may not be associated with subroutine"
          " designator '%s'"_err_en_US;
  } else if (lhsProcedure->IsSubroutine() && rhsProcedure->IsFunction()) {
    msg = "Subroutine %s may not be associated with function"
          " designator '%s'"_err_en_US;
  } else if (lhsProcedure->HasExplicitInterface() &&
      !rhsProcedure->HasExplicitInterface()) {
    // Section 10.2.2.4, paragraph 3 prohibits associating a procedure pointer
    // that has an explicit interface with a procedure whose characteristics
    // don't match.  That's the case if the target procedure has an implicit
    // interface.  But this case is allowed by several other compilers as long
    // as the explicit interface can be called via an implicit interface.
    if (!lhsProcedure->CanBeCalledViaImplicitInterface()) {
      msg = "Procedure %s with explicit interface that cannot be called via "
            "an implicit interface cannot be associated with procedure "
            "designator with an implicit interface"_err_en_US;
    }
  } else if (!lhsProcedure->HasExplicitInterface() &&
      rhsProcedure->HasExplicitInterface()) {
    // OK if the target can be called via an implicit interface
    if (!rhsProcedure->CanBeCalledViaImplicitInterface() &&
        !specificIntrinsic) {
      msg = "Procedure %s with implicit interface may not be associated "
            "with procedure designator '%s' with explicit interface that "
            "cannot be called via an implicit interface"_err_en_US;
    }
  } else {
    msg = "Procedure %s associated with incompatible procedure"
          " designator '%s': %s"_err_en_US;
  }
  return msg;
}

const Symbol *UnwrapWholeSymbolDataRef(const DataRef &dataRef) {
  const SymbolRef *p{std::get_if<SymbolRef>(&dataRef.u)};
  return p ? &p->get() : nullptr;
}

const Symbol *UnwrapWholeSymbolDataRef(const std::optional<DataRef> &dataRef) {
  return dataRef ? UnwrapWholeSymbolDataRef(*dataRef) : nullptr;
}

const Symbol *UnwrapWholeSymbolOrComponentDataRef(const DataRef &dataRef) {
  if (const Component * c{std::get_if<Component>(&dataRef.u)}) {
    return c->base().Rank() == 0 ? &c->GetLastSymbol() : nullptr;
  } else {
    return UnwrapWholeSymbolDataRef(dataRef);
  }
}

const Symbol *UnwrapWholeSymbolOrComponentDataRef(
    const std::optional<DataRef> &dataRef) {
  return dataRef ? UnwrapWholeSymbolOrComponentDataRef(*dataRef) : nullptr;
}

const Symbol *UnwrapWholeSymbolOrComponentOrCoarrayRef(const DataRef &dataRef) {
  if (const CoarrayRef * c{std::get_if<CoarrayRef>(&dataRef.u)}) {
    return UnwrapWholeSymbolOrComponentOrCoarrayRef(c->base());
  } else {
    return UnwrapWholeSymbolOrComponentDataRef(dataRef);
  }
}

const Symbol *UnwrapWholeSymbolOrComponentOrCoarrayRef(
    const std::optional<DataRef> &dataRef) {
  return dataRef ? UnwrapWholeSymbolOrComponentOrCoarrayRef(*dataRef) : nullptr;
}

// GetLastPointerSymbol()
static const Symbol *GetLastPointerSymbol(const Symbol &symbol) {
  return IsPointer(GetAssociationRoot(symbol)) ? &symbol : nullptr;
}
static const Symbol *GetLastPointerSymbol(const SymbolRef &symbol) {
  return GetLastPointerSymbol(*symbol);
}
static const Symbol *GetLastPointerSymbol(const Component &x) {
  const Symbol &c{x.GetLastSymbol()};
  return IsPointer(c) ? &c : GetLastPointerSymbol(x.base());
}
static const Symbol *GetLastPointerSymbol(const NamedEntity &x) {
  const auto *c{x.UnwrapComponent()};
  return c ? GetLastPointerSymbol(*c) : GetLastPointerSymbol(x.GetLastSymbol());
}
static const Symbol *GetLastPointerSymbol(const ArrayRef &x) {
  return GetLastPointerSymbol(x.base());
}
static const Symbol *GetLastPointerSymbol(const CoarrayRef &x) {
  return nullptr;
}
const Symbol *GetLastPointerSymbol(const DataRef &x) {
  return common::visit(
      [](const auto &y) { return GetLastPointerSymbol(y); }, x.u);
}

template <> semantics::Attrs GetAttrs<Expr<SomeType>>(const Expr<SomeType> &x) {
  if (IsVariable(x)) {
    if (const auto *procRef{UnwrapProcedureRef(x)}) {
      if (const Symbol *interface{procRef->proc().GetInterfaceSymbol()}) {
        if (const auto *details{
                interface->detailsIf<semantics::SubprogramDetails>()}) {
          if (details->isFunction() &&
              details->result().attrs().test(semantics::Attr::POINTER)) {
            // N.B.: POINTER becomes TARGET in SetAttrsFromAssociation()
            return details->result().attrs();
          }
        }
      }
    }
  }
  if (const Symbol *symbol{GetLastSymbol(x)}) {
    return symbol->attrs();
  } else {
    return {};
  }
}

template <TypeCategory TO, TypeCategory FROM>
static std::optional<Expr<SomeType>> DataConstantConversionHelper(
    FoldingContext &context, const DynamicType &toType,
    const Expr<SomeType> &expr) {
  if (!common::IsValidKindOfIntrinsicType(FROM, toType.kind())) {
    return std::nullopt;
  }
  DynamicType sizedType{FROM, toType.kind()};
  if (auto sized{
          Fold(context, ConvertToType(sizedType, Expr<SomeType>{expr}))}) {
    if (const auto *w{UnwrapExpr<Expr<Type<FROM>>>(*sized)}) {
      using FromType = Type<FROM>;
      const int kind{w->kind()};
      if (IsValidKindOfIntrinsicType(TO, kind)) {
        if (const auto *fromConst{UnwrapExpr<Constant<FromType>>(*w)}) {
          using LogicalType = value::LogicalValue;
          using ElementType = std::conditional_t<TO == TypeCategory::Logical,
              LogicalType, typename LogicalType::Word>;
          std::vector<ElementType> values;
          auto at{fromConst->lbounds()};
          auto shape{fromConst->shape()};
          for (auto n{GetSize(shape)}; n-- > 0;
              fromConst->IncrementSubscripts(at)) {
            auto elt{fromConst->At(at)};
            if constexpr (TO == TypeCategory::Logical) {
              values.emplace_back(kind, elt);
            } else {
              values.emplace_back(elt.word());
            }
          }
          return {AsGenericExpr(AsExpr(Constant<Type<TO>>{
              kind, std::move(values), std::move(shape), Type<TO>{kind}}))};
        }
      }
    }
  }
  return std::nullopt;
}

std::optional<Expr<SomeType>> DataConstantConversionExtension(
    FoldingContext &context, const DynamicType &toType,
    const Expr<SomeType> &expr0) {
  Expr<SomeType> expr{Fold(context, Expr<SomeType>{expr0})};
  if (!IsActuallyConstant(expr)) {
    return std::nullopt;
  }
  if (auto fromType{expr.GetType()}) {
    if (toType.category() == TypeCategory::Logical &&
        fromType->category() == TypeCategory::Integer) {
      return DataConstantConversionHelper<TypeCategory::Logical,
          TypeCategory::Integer>(context, toType, expr);
    }
    if (toType.category() == TypeCategory::Integer &&
        fromType->category() == TypeCategory::Logical) {
      return DataConstantConversionHelper<TypeCategory::Integer,
          TypeCategory::Logical>(context, toType, expr);
    }
  }
  return std::nullopt;
}

bool IsAllocatableOrPointerObject(const Expr<SomeType> &expr) {
  const semantics::Symbol *sym{UnwrapWholeSymbolOrComponentDataRef(expr)};
  return (sym &&
             semantics::IsAllocatableOrObjectPointer(&sym->GetUltimate())) ||
      evaluate::IsObjectPointer(expr) || evaluate::IsNullAllocatable(&expr);
}

bool IsAllocatableDesignator(const Expr<SomeType> &expr) {
  // Allocatable sub-objects are not themselves allocatable (9.5.3.1 NOTE 2).
  if (const semantics::Symbol *
      sym{UnwrapWholeSymbolOrComponentOrCoarrayRef(expr)}) {
    return semantics::IsAllocatable(sym->GetUltimate());
  }
  return false;
}

bool MayBePassedAsAbsentOptional(const Expr<SomeType> &expr) {
  const semantics::Symbol *sym{UnwrapWholeSymbolOrComponentDataRef(expr)};
  // 15.5.2.12 1. is pretty clear that an unallocated allocatable/pointer actual
  // may be passed to a non-allocatable/non-pointer optional dummy. Note that
  // other compilers (like nag, nvfortran, ifort, gfortran and xlf) seems to
  // ignore this point in intrinsic contexts (e.g CMPLX argument).
  return (sym && semantics::IsOptional(*sym)) ||
      IsAllocatableOrPointerObject(expr);
}

static std::optional<std::string> GetScalarConstantValueAsStdString(
    const Expr<SomeType> &expr) {
  if (std::optional<value::CharacterValue> chValue{
          GetScalarConstantValue<Ascii>(AsciiKind, expr)}) {
    return chValue->AsStdString();
  }
  return std::nullopt;
}

std::optional<Expr<SomeType>> HollerithToBOZ(FoldingContext &context,
    const Expr<SomeType> &expr, const DynamicType &type) {
  if (std::optional<std::string> chValue{
          GetScalarConstantValueAsStdString(expr)}) {
    // Pad on the right with spaces when short, truncate the right if long.
    auto bytes{static_cast<std::size_t>(
        ToInt64(type.MeasureSizeInBytes(context, false)).value())};
    BOZLiteralConstant bits{LargestRealKind, 0};
    for (std::size_t j{0}; j < bytes; ++j) {
      auto idx{isHostLittleEndian ? j : bytes - j - 1};
      char ch{idx >= chValue->size() ? ' ' : chValue->at(idx)};
      BOZLiteralConstant chBOZ{LargestRealKind, static_cast<unsigned char>(ch)};
      bits = bits.IOR(chBOZ.SHIFTL(8 * j));
    }
    return ConvertToType(type, Expr<SomeType>{bits});
  } else {
    return std::nullopt;
  }
}

// Extracts a whole symbol being used as a bound of a dummy argument,
// possibly wrapped with parentheses or MAX(0, ...).
// Works with any integer expression.
template <typename T> const Symbol *GetBoundSymbol(const Expr<T> &);
const Symbol *GetBoundSymbol(const Expr<Type<TypeCategory::Integer>> &expr) {
  using T = Type<TypeCategory::Integer>;
  const int kind{expr.kind()};
  return common::visit(
      common::visitors{
          [](const Extremum<T> &max) -> const Symbol * {
            if (max.ordering == Ordering::Greater) {
              if (auto zero{ToInt64(max.left())}; zero && *zero == 0) {
                return GetBoundSymbol(max.right());
              }
            }
            return nullptr;
          },
          [](const Parentheses<T> &x) { return GetBoundSymbol(x.left()); },
          [](const Designator<T> &x) -> const Symbol * {
            if (const auto *ref{std::get_if<SymbolRef>(&x.u)}) {
              return &**ref;
            }
            return nullptr;
          },
          [kind](const Convert<T, TypeCategory::Integer> &x) -> const Symbol * {
            const auto &y{x.left()};
            if (y.kind() <= kind) {
              return GetBoundSymbol(y);
            } else {
              return nullptr;
            }
          },
          [](const auto &) -> const Symbol * { return nullptr; },
      },
      expr.u);
}

template <typename T>
std::optional<bool> AreEquivalentInInterface(
    const Expr<T> &x, const Expr<T> &y) {
  auto xVal{ToInt64(x)};
  auto yVal{ToInt64(y)};
  if (xVal && yVal) {
    return *xVal == *yVal;
  } else if (xVal || yVal) {
    return false;
  }
  const Symbol *xSym{GetBoundSymbol(x)};
  const Symbol *ySym{GetBoundSymbol(y)};
  if (xSym && ySym) {
    if (&xSym->GetUltimate() == &ySym->GetUltimate()) {
      return true; // USE/host associated same symbol
    }
    auto xNum{semantics::GetDummyArgumentNumber(xSym)};
    auto yNum{semantics::GetDummyArgumentNumber(ySym)};
    if (xNum && yNum) {
      if (*xNum == *yNum) {
        auto xType{DynamicType::From(*xSym)};
        auto yType{DynamicType::From(*ySym)};
        return xType && yType && xType->IsEquivalentTo(*yType);
      }
    }
    return false;
  } else if (xSym || ySym) {
    return false;
  }
  // Neither expression is an integer constant or a whole symbol.
  if (x == y) {
    return true;
  } else {
    return std::nullopt; // not sure
  }
}
template std::optional<bool> AreEquivalentInInterface<SubscriptInteger>(
    const Expr<SubscriptInteger> &, const Expr<SubscriptInteger> &);

bool CheckForCoindexedObject(parser::ContextualMessages &messages,
    const std::optional<ActualArgument> &arg, const std::string &procName,
    const std::string &argName) {
  if (arg && ExtractCoarrayRef(arg->UnwrapExpr())) {
    messages.Say(arg->sourceLocation(),
        "'%s' argument to '%s' may not be a coindexed object"_err_en_US,
        argName, procName);
    return false;
  } else {
    return true;
  }
}

bool CheckForSymbolMatch(const Expr<SomeType> *lhs, const Expr<SomeType> *rhs) {
  if (lhs && rhs) {
    if (SymbolVector lhsSymbols{GetSymbolVector(*lhs)}; !lhsSymbols.empty()) {
      const Symbol &first{*lhsSymbols.front()};
      for (const Symbol &symbol : GetSymbolVector(*rhs)) {
        if (first == symbol) {
          return true;
        }
      }
    }
  }
  return false;
}

namespace operation {
template <typename T> Expr<SomeType> AsSomeExpr(const T &x) {
  return AsGenericExpr(common::Clone(x));
}

template <bool IgnoreResizingConverts>
struct ArgumentExtractor
    : public Traverse<ArgumentExtractor<IgnoreResizingConverts>,
          std::pair<operation::Operator, std::vector<Expr<SomeType>>>, false> {
  using Arguments = std::vector<Expr<SomeType>>;
  using Result = std::pair<operation::Operator, Arguments>;
  using Base =
      Traverse<ArgumentExtractor<IgnoreResizingConverts>, Result, false>;
  static constexpr auto IgnoreResizes{IgnoreResizingConverts};
  static constexpr auto Logical{common::TypeCategory::Logical};
  ArgumentExtractor() : Base(*this) {}

  Result Default() const { return {}; }

  using Base::operator();

  Result operator()(const Constant<Type<Logical>> &x) const {
    if (const auto &val{x.GetScalarValue()}) {
      return val->IsTrue()
          ? std::make_pair(operation::Operator::True, Arguments{})
          : std::make_pair(operation::Operator::False, Arguments{});
    }
    return Default();
  }

  template <typename R> Result operator()(const FunctionRef<R> &x) const {
    Result result{operation::OperationCode(x.proc()), {}};
    for (size_t i{0}, e{x.arguments().size()}; i != e; ++i) {
      if (auto *e{x.UnwrapArgExpr(i)}) {
        result.second.push_back(*e);
      }
    }
    return result;
  }

  template <typename D, typename R, typename... Os>
  Result operator()(const Operation<D, R, Os...> &x) const {
    if constexpr (std::is_same_v<D, Parentheses<R>>) {
      // Ignore top-level parentheses.
      return (*this)(x.template operand<0>());
    }
    if constexpr (IgnoreResizes && std::is_same_v<D, Convert<R, R::category>>) {
      // Ignore conversions within the same category.
      // Atomic operations on int(kind=1) may be implicitly widened
      // to int(kind=4) for example.
      return (*this)(x.template operand<0>());
    } else {
      return std::make_pair(operation::OperationCode(x.derived()),
          OperationArgs(x, std::index_sequence_for<Os...>{}));
    }
  }

  template <typename T> Result operator()(const Designator<T> &x) const {
    return {operation::OperationCode(x), {AsSomeExpr(x)}};
  }

  template <typename T> Result operator()(const Constant<T> &x) const {
    return {operation::OperationCode(x), {AsSomeExpr(x)}};
  }

  template <typename T> Result operator()(const ConditionalExpr<T> &x) const {
    // Return the condition and then/else branches as immediate operands;
    // nested conditionals are not permitted in an OpenMP atomic context.
    return {Operator::Conditional,
        {AsSomeExpr(x.condition()), AsSomeExpr(x.thenValue()),
            AsSomeExpr(x.elseValue())}};
  }

  template <typename... Rs>
  Result Combine(Result &&result, Rs &&...results) const {
    // There shouldn't be any combining needed, since we're stopping the
    // traversal at the top-level operation, but implement one that picks
    // the first non-empty result.
    if constexpr (sizeof...(Rs) == 0) {
      return std::move(result);
    } else {
      if (!result.second.empty()) {
        return std::move(result);
      } else {
        return Combine(std::move(results)...);
      }
    }
  }

private:
  template <typename D, typename R, typename... Os, size_t... Is>
  Arguments OperationArgs(
      const Operation<D, R, Os...> &x, std::index_sequence<Is...>) const {
    return Arguments{Expr<SomeType>(x.template operand<Is>())...};
  }
};
} // namespace operation

std::string operation::ToString(operation::Operator op) {
  switch (op) {
  case Operator::Unknown:
    return "??";
  case Operator::Add:
    return "+";
  case Operator::And:
    return "AND";
  case Operator::Associated:
    return "ASSOCIATED";
  case Operator::Call:
    return "function-call";
  case Operator::Conditional:
    return "conditional";
  case Operator::Constant:
    return "constant";
  case Operator::Convert:
    return "type-conversion";
  case Operator::Div:
    return "/";
  case Operator::Eq:
    return "==";
  case Operator::Eqv:
    return "EQV";
  case Operator::False:
    return ".FALSE.";
  case Operator::Ge:
    return ">=";
  case Operator::Gt:
    return ">";
  case Operator::Identity:
    return "identity";
  case Operator::Intrinsic:
    return "intrinsic";
  case Operator::Le:
    return "<=";
  case Operator::Lt:
    return "<";
  case Operator::Max:
    return "MAX";
  case Operator::Min:
    return "MIN";
  case Operator::Mul:
    return "*";
  case Operator::Ne:
    return "/=";
  case Operator::Neqv:
    return "NEQV/EOR";
  case Operator::Not:
    return "NOT";
  case Operator::Or:
    return "OR";
  case Operator::Pow:
    return "**";
  case Operator::Resize:
    return "resize";
  case Operator::Sub:
    return "-";
  case Operator::True:
    return ".TRUE.";
  }
  llvm_unreachable("Unhandler operator");
}

operation::Operator operation::OperationCode(const Relational<SomeType> &op) {
  return common::visit([](auto &&s) { return OperationCode(s); }, op.u);
}

operation::Operator operation::OperationCode(const ProcedureDesignator &proc) {
  Operator code{llvm::StringSwitch<Operator>(proc.GetName())
          .Case("associated", Operator::Associated)
          .Case("min", Operator::Min)
          .Case("max", Operator::Max)
          .Case("iand", Operator::And)
          .Case("ior", Operator::Or)
          .Case("ieor", Operator::Neqv)
          .Default(Operator::Call)};
  if (code == Operator::Call && proc.GetSpecificIntrinsic()) {
    return Operator::Intrinsic;
  }
  return code;
}

std::pair<operation::Operator, std::vector<Expr<SomeType>>>
GetTopLevelOperationIgnoreResizing(const Expr<SomeType> &expr) {
  return operation::ArgumentExtractor<true>{}(expr);
}

std::pair<operation::Operator, std::vector<Expr<SomeType>>>
GetTopLevelOperation(const Expr<SomeType> &expr) {
  return operation::ArgumentExtractor<false>{}(expr);
}

namespace operation {
struct ConvertCollector
    : public Traverse<ConvertCollector,
          std::pair<std::optional<Expr<SomeType>>, std::vector<DynamicType>>,
          false> {
  using Result =
      std::pair<std::optional<Expr<SomeType>>, std::vector<DynamicType>>;
  using Base = Traverse<ConvertCollector, Result, false>;
  ConvertCollector() : Base(*this) {}

  Result Default() const { return {}; }

  using Base::operator();

  template <typename T> Result operator()(const Designator<T> &x) const {
    return {AsSomeExpr(x), {}};
  }

  template <typename T> Result operator()(const FunctionRef<T> &x) const {
    return {AsSomeExpr(x), {}};
  }

  template <typename T> Result operator()(const Constant<T> &x) const {
    return {AsSomeExpr(x), {}};
  }

  template <typename D, typename R, typename... Os>
  Result operator()(const Operation<D, R, Os...> &x) const {
    if constexpr (std::is_same_v<D, Parentheses<R>>) {
      // Ignore parentheses.
      return (*this)(x.template operand<0>());
    } else if constexpr (is_convert_v<D>) {
      // Convert should always have a typed result, so it should be safe to
      // dereference x.GetType().
      return Combine(
          {std::nullopt, {*x.GetType()}}, (*this)(x.template operand<0>()));
    } else if constexpr (is_complex_constructor_v<D>) {
      // This is a conversion iff the imaginary operand is 0.
      if (IsZero(x.template operand<1>())) {
        return Combine(
            {std::nullopt, {*x.GetType()}}, (*this)(x.template operand<0>()));
      } else {
        return {AsSomeExpr(x.derived()), {}};
      }
    } else {
      return {AsSomeExpr(x.derived()), {}};
    }
  }

  template <typename T> Result operator()(const ConditionalExpr<T> &x) const {
    // ConvertCollector tracks the typed-value conversion chain (for OMP ATOMIC
    // validation); the condition is a LOGICAL(4) selector, not a value output,
    // so only the value branches are collected.
    return Combine((*this)(x.thenValue()), (*this)(x.elseValue()));
  }

  template <typename... Rs>
  Result Combine(Result &&result, Rs &&...results) const {
    Result v(std::move(result));
    auto setValue{[](std::optional<Expr<SomeType>> &x,
                      std::optional<Expr<SomeType>> &&y) {
      assert((!x.has_value() || !y.has_value()) && "Multiple designators");
      if (!x.has_value()) {
        x = std::move(y);
      }
    }};
    auto moveAppend{[](auto &accum, auto &&other) {
      for (auto &&s : other) {
        accum.push_back(std::move(s));
      }
    }};
    (setValue(v.first, std::move(results).first), ...);
    (moveAppend(v.second, std::move(results).second), ...);
    return v;
  }

private:
  template <typename A> static bool IsZero(const A &x) { return false; }
  template <typename T> static bool IsZero(const Expr<T> &x) {
    return common::visit([](auto &&s) { return IsZero(s); }, x.u);
  }
  template <typename T> static bool IsZero(const Constant<T> &x) {
    if (auto &&maybeScalar{x.GetScalarValue()}) {
      return maybeScalar->IsZero();
    } else {
      return false;
    }
  }

  template <typename T> struct is_convert {
    // ComplexComponent is a conversion from complex to real.
    static constexpr bool value{std::is_same_v<T, ComplexComponent>};
  };
  template <typename T, common::TypeCategory C>
  struct is_convert<Convert<T, C>> {
    static constexpr bool value{true};
  };
  template <typename T>
  static constexpr bool is_convert_v{is_convert<T>::value};

  template <typename T> struct is_complex_constructor {
    static constexpr bool value{std::is_same_v<T, ComplexConstructor>};
  };
  template <typename T>
  static constexpr bool is_complex_constructor_v{
      is_complex_constructor<T>::value};
};
} // namespace operation

std::optional<Expr<SomeType>> GetConvertInput(const Expr<SomeType> &x) {
  // This returns Expr<SomeType>{x} when x is a designator/functionref/constant.
  return operation::ConvertCollector{}(x).first;
}

bool IsSameOrConvertOf(const Expr<SomeType> &expr, const Expr<SomeType> &x) {
  // Check if expr is same as x, or a sequence of Convert operations on x.
  if (expr == x) {
    return true;
  } else if (auto maybe{GetConvertInput(expr)}) {
    return *maybe == x;
  } else {
    return false;
  }
}

struct VariableFinder : public evaluate::AnyTraverse<VariableFinder> {
  using Base = evaluate::AnyTraverse<VariableFinder>;
  using SomeExpr = Expr<SomeType>;
  VariableFinder(const SomeExpr &v) : Base(*this), var(v) {}

  using Base::operator();

  template <typename T>
  bool operator()(const evaluate::Designator<T> &x) const {
    return evaluate::AsGenericExpr(common::Clone(x)) == var;
  }

  template <typename T>
  bool operator()(const evaluate::FunctionRef<T> &x) const {
    return evaluate::AsGenericExpr(common::Clone(x)) == var;
  }

private:
  const SomeExpr &var;
};

bool IsVarSubexpressionOf(
    const Expr<SomeType> &sub, const Expr<SomeType> &super) {
  return VariableFinder{sub}(super);
}

std::optional<int> CountDerivedTypeAncestors(const semantics::Scope &scope) {
  if (scope.IsDerivedType()) {
    for (auto iter{scope.cbegin()}; iter != scope.cend(); ++iter) {
      const Symbol &symbol{*iter->second};
      if (symbol.test(Symbol::Flag::ParentComp)) {
        if (const semantics::DeclTypeSpec *type{symbol.GetType()}) {
          if (const semantics::DerivedTypeSpec *derived{type->AsDerived()}) {
            const semantics::Scope *parent{derived->scope()};
            if (!parent) {
              parent = derived->typeSymbol().scope();
            }
            if (parent) {
              if (auto parentDepth{CountDerivedTypeAncestors(*parent)}) {
                return 1 + *parentDepth;
              }
            }
          }
        }
        return std::nullopt; // error recovery
      }
    }
    return 0;
  } else {
    return std::nullopt; // error recovery
  }
}

} // namespace Fortran::evaluate

namespace Fortran::semantics {

const Symbol &ResolveAssociations(
    const Symbol &original, bool stopAtTypeGuard) {
  const Symbol &symbol{original.GetUltimate()};
  if (const auto *details{symbol.detailsIf<AssocEntityDetails>()}) {
    if (!details->rank() /* not RANK(n) or RANK(*) */ &&
        !(stopAtTypeGuard && details->isTypeGuard())) {
      if (const Symbol * nested{UnwrapWholeSymbolDataRef(details->expr())}) {
        return ResolveAssociations(*nested);
      }
    }
  }
  return symbol;
}

// When a construct association maps to a variable, and that variable
// is not an array with a vector-valued subscript, return the base
// Symbol of that variable, else nullptr.  Descends into other construct
// associations when one associations maps to another.
static const Symbol *GetAssociatedVariable(const AssocEntityDetails &details) {
  if (const auto &expr{details.expr()}) {
    if (IsVariable(*expr) && !HasVectorSubscript(*expr)) {
      if (const Symbol * varSymbol{GetFirstSymbol(*expr)}) {
        return &GetAssociationRoot(*varSymbol);
      }
    }
  }
  return nullptr;
}

const Symbol &GetAssociationRoot(const Symbol &original, bool stopAtTypeGuard) {
  const Symbol &symbol{ResolveAssociations(original, stopAtTypeGuard)};
  if (const auto *details{symbol.detailsIf<AssocEntityDetails>()}) {
    if (const Symbol * root{GetAssociatedVariable(*details)}) {
      return *root;
    }
  }
  return symbol;
}

const Symbol *GetMainEntry(const Symbol *symbol) {
  if (symbol) {
    if (const auto *subpDetails{symbol->detailsIf<SubprogramDetails>()}) {
      if (const Scope * scope{subpDetails->entryScope()}) {
        if (const Symbol * main{scope->symbol()}) {
          return main;
        }
      }
    }
  }
  return symbol;
}

bool IsVariableName(const Symbol &original) {
  const Symbol &ultimate{original.GetUltimate()};
  return !IsNamedConstant(ultimate) &&
      (ultimate.has<ObjectEntityDetails>() ||
          ultimate.has<AssocEntityDetails>());
}

static bool IsPureProcedureImpl(
    const Symbol &original, semantics::UnorderedSymbolSet &set) {
  // An ENTRY is pure if its containing subprogram is
  const Symbol &symbol{DEREF(GetMainEntry(&original.GetUltimate()))};
  if (set.find(symbol) != set.end()) {
    return true;
  }
  set.emplace(symbol);
  if (const auto *procDetails{symbol.detailsIf<ProcEntityDetails>()}) {
    if (procDetails->procInterface()) {
      // procedure with a pure interface
      return IsPureProcedureImpl(*procDetails->procInterface(), set);
    }
  } else if (const auto *details{symbol.detailsIf<ProcBindingDetails>()}) {
    return IsPureProcedureImpl(details->symbol(), set);
  } else if (!IsProcedure(symbol)) {
    return false;
  }
  if (IsStmtFunction(symbol)) {
    // Section 15.7(1) states that a statement function is PURE if it does not
    // reference an IMPURE procedure or a VOLATILE variable
    if (const auto &expr{symbol.get<SubprogramDetails>().stmtFunction()}) {
      for (const SymbolRef &ref : evaluate::CollectSymbols(*expr)) {
        if (&*ref == &symbol) {
          return false; // error recovery, recursion is caught elsewhere
        }
        if (IsFunction(*ref) && !IsPureProcedureImpl(*ref, set)) {
          return false;
        }
        if (ref->GetUltimate().attrs().test(Attr::VOLATILE)) {
          return false;
        }
      }
    }
    return true; // statement function was not found to be impure
  }
  if (symbol.attrs().test(Attr::SIMPLE)) {
    return true; // SIMPLE implies PURE; F2023 15.8
  }
  return symbol.attrs().test(Attr::PURE) ||
      (symbol.attrs().test(Attr::ELEMENTAL) &&
          !symbol.attrs().test(Attr::IMPURE));
}

bool IsPureProcedure(const Symbol &original) {
  semantics::UnorderedSymbolSet set;
  return IsPureProcedureImpl(original, set);
}

bool IsPureProcedure(const Scope &scope) {
  const Symbol *symbol{scope.GetSymbol()};
  return symbol && IsPureProcedure(*symbol);
}

bool IsSimpleProcedure(const Symbol &original) {
  // An ENTRY is SIMPLE if its containing subprogram is
  return DEREF(GetMainEntry(&original.GetUltimate()))
      .attrs()
      .test(Attr::SIMPLE);
}

bool IsSimpleProcedure(const Scope &scope) {
  const Symbol *symbol{scope.GetSymbol()};
  return symbol && IsSimpleProcedure(*symbol);
}

bool IsExplicitlyImpureProcedure(const Symbol &original) {
  // An ENTRY is IMPURE if its containing subprogram is so
  return DEREF(GetMainEntry(&original.GetUltimate()))
      .attrs()
      .test(Attr::IMPURE);
}

bool IsElementalProcedure(const Symbol &original) {
  // An ENTRY is elemental if its containing subprogram is
  const Symbol &symbol{DEREF(GetMainEntry(&original.GetUltimate()))};
  if (IsProcedure(symbol)) {
    auto &foldingContext{symbol.owner().context().foldingContext()};
    auto restorer{foldingContext.messages().DiscardMessages()};
    auto proc{evaluate::characteristics::Procedure::Characterize(
        symbol, foldingContext)};
    return proc &&
        proc->attrs.test(evaluate::characteristics::Procedure::Attr::Elemental);
  } else {
    return false;
  }
}

bool IsFunction(const Symbol &symbol) {
  const Symbol &ultimate{symbol.GetUltimate()};
  return ultimate.test(Symbol::Flag::Function) ||
      (!ultimate.test(Symbol::Flag::Subroutine) &&
          common::visit(
              common::visitors{
                  [](const SubprogramDetails &x) { return x.isFunction(); },
                  [](const ProcEntityDetails &x) {
                    const Symbol *ifc{x.procInterface()};
                    return x.type() || (ifc && IsFunction(*ifc));
                  },
                  [](const ProcBindingDetails &x) {
                    return IsFunction(x.symbol());
                  },
                  [](const auto &) { return false; },
              },
              ultimate.details()));
}

bool IsFunction(const Scope &scope) {
  const Symbol *symbol{scope.GetSymbol()};
  return symbol && IsFunction(*symbol);
}

bool IsProcedure(const Symbol &symbol) {
  return common::visit(common::visitors{
                           [&symbol](const SubprogramDetails &) {
                             const Scope *scope{symbol.scope()};
                             // Main programs & BLOCK DATA are not procedures.
                             return !scope ||
                                 scope->kind() == Scope::Kind::Subprogram;
                           },
                           [](const SubprogramNameDetails &) { return true; },
                           [](const ProcEntityDetails &) { return true; },
                           [](const GenericDetails &) { return true; },
                           [](const ProcBindingDetails &) { return true; },
                           [](const auto &) { return false; },
                       },
      symbol.GetUltimate().details());
}

bool IsProcedure(const Scope &scope) {
  const Symbol *symbol{scope.GetSymbol()};
  return symbol && IsProcedure(*symbol);
}

bool IsProcedurePointer(const Symbol &original) {
  const Symbol &symbol{GetAssociationRoot(original)};
  return IsPointer(symbol) && IsProcedure(symbol);
}

bool IsProcedurePointer(const Symbol *symbol) {
  return symbol && IsProcedurePointer(*symbol);
}

bool IsObjectPointer(const Symbol *original) {
  if (original) {
    const Symbol &symbol{GetAssociationRoot(*original)};
    return IsPointer(symbol) && !IsProcedure(symbol);
  } else {
    return false;
  }
}

bool IsAllocatableOrObjectPointer(const Symbol *original) {
  if (original) {
    const Symbol &ultimate{original->GetUltimate()};
    if (const auto *assoc{ultimate.detailsIf<AssocEntityDetails>()}) {
      // Only SELECT RANK construct entities can be ALLOCATABLE/POINTER.
      return (assoc->rank() || assoc->IsAssumedSize() ||
                 assoc->IsAssumedRank()) &&
          IsAllocatableOrObjectPointer(UnwrapWholeSymbolDataRef(assoc->expr()));
    } else {
      return IsAllocatable(ultimate) ||
          (IsPointer(ultimate) && !IsProcedure(ultimate));
    }
  } else {
    return false;
  }
}

const Symbol *FindCommonBlockContaining(const Symbol &original) {
  const Symbol &root{GetAssociationRoot(original)};
  const auto *details{root.detailsIf<ObjectEntityDetails>()};
  return details ? details->commonBlock() : nullptr;
}

// 3.11 automatic data object
bool IsAutomatic(const Symbol &original) {
  const Symbol &symbol{original.GetUltimate()};
  if (const auto *object{symbol.detailsIf<ObjectEntityDetails>()}) {
    if (!object->isDummy() && !IsAllocatable(symbol) && !IsPointer(symbol)) {
      if (const DeclTypeSpec * type{symbol.GetType()}) {
        // If a type parameter value is not a constant expression, the
        // object is automatic.
        if (type->category() == DeclTypeSpec::Character) {
          if (const auto &length{
                  type->characterTypeSpec().length().GetExplicit()}) {
            if (!evaluate::IsConstantExpr(*length)) {
              return true;
            }
          }
        } else if (const DerivedTypeSpec * derived{type->AsDerived()}) {
          for (const auto &pair : derived->parameters()) {
            if (const auto &value{pair.second.GetExplicit()}) {
              if (!evaluate::IsConstantExpr(*value)) {
                return true;
              }
            }
          }
        }
      }
      // If an array bound is not a constant expression, the object is
      // automatic.
      for (const ShapeSpec &dim : object->shape()) {
        if (const auto &lb{dim.lbound().GetExplicit()}) {
          if (!evaluate::IsConstantExpr(*lb)) {
            return true;
          }
        }
        if (const auto &ub{dim.ubound().GetExplicit()}) {
          if (!evaluate::IsConstantExpr(*ub)) {
            return true;
          }
        }
      }
    }
  }
  return false;
}

bool IsSaved(const Symbol &original) {
  const Symbol &symbol{GetAssociationRoot(original)};
  const Scope &scope{symbol.owner()};
  const common::LanguageFeatureControl &features{
      scope.context().languageFeatures()};
  auto scopeKind{scope.kind()};
  if (symbol.has<AssocEntityDetails>()) {
    return false; // ASSOCIATE(non-variable)
  } else if (scopeKind == Scope::Kind::DerivedType) {
    return false; // this is a component
  } else if (symbol.attrs().test(Attr::SAVE)) {
    // explicit or implied SAVE attribute
    // N.B.: semantics sets implied SAVE for main program
    // local variables whose derived types have coarray
    // potential subobject components.
    return true;
  } else if (IsDummy(symbol) || IsFunctionResult(symbol) ||
      IsAutomatic(symbol) || IsNamedConstant(symbol)) {
    return false;
  } else if (scopeKind == Scope::Kind::Module ||
      (scopeKind == Scope::Kind::MainProgram &&
          (symbol.attrs().test(Attr::TARGET) || evaluate::IsCoarray(symbol)))) {
    // 8.5.16p4
    // In main programs, implied SAVE matters only for pointer
    // initialization targets and coarrays.
    return true;
  } else if (scopeKind == Scope::Kind::MainProgram &&
      (features.IsEnabled(common::LanguageFeature::SaveMainProgram) ||
          (features.IsEnabled(
               common::LanguageFeature::SaveBigMainProgramVariables) &&
              symbol.size() > 32))) {
    // With SaveBigMainProgramVariables, keeping all unsaved main program
    // variables of 32 bytes or less on the stack allows keeping numerical and
    // logical scalars, small scalar characters or derived, small arrays, and
    // scalar descriptors on the stack. This leaves more room for lower level
    // optimizers to do register promotion or get easy aliasing information.
    return true;
  } else if (features.IsEnabled(common::LanguageFeature::DefaultSave) &&
      (scopeKind == Scope::Kind::MainProgram ||
          (scope.kind() == Scope::Kind::Subprogram &&
              !(scope.symbol() &&
                  scope.symbol()->attrs().test(Attr::RECURSIVE))))) {
    // -fno-automatic/-save/-Msave option applies to all objects in executable
    // main programs and subprograms unless they are explicitly RECURSIVE.
    return true;
  } else if (symbol.test(Symbol::Flag::InDataStmt)) {
    return true;
  } else if (const auto *object{symbol.detailsIf<ObjectEntityDetails>()};
      object && object->init()) {
    return true;
  } else if (IsProcedurePointer(symbol) && symbol.has<ProcEntityDetails>() &&
      symbol.get<ProcEntityDetails>().init()) {
    return true;
  } else if (scope.hasSAVE()) {
    return true; // bare SAVE statement
  } else if (const Symbol *block{FindCommonBlockContaining(symbol)};
      block && block->attrs().test(Attr::SAVE)) {
    return true; // in COMMON with SAVE
  } else {
    return false;
  }
}

bool IsDummy(const Symbol &symbol) {
  return common::visit(
      common::visitors{[](const EntityDetails &x) { return x.isDummy(); },
          [](const ObjectEntityDetails &x) { return x.isDummy(); },
          [](const ProcEntityDetails &x) { return x.isDummy(); },
          [](const SubprogramDetails &x) { return x.isDummy(); },
          [](const auto &) { return false; }},
      ResolveAssociations(symbol).details());
}

bool IsAssumedRank(const Symbol &original) {
  if (const auto *assoc{original.detailsIf<semantics::AssocEntityDetails>()}) {
    if (assoc->rank()) {
      return false; // in RANK(n) or RANK(*)
    } else if (assoc->IsAssumedRank()) {
      return true; // RANK DEFAULT
    }
  }
  const Symbol &symbol{semantics::ResolveAssociations(original)};
  const auto *object{symbol.detailsIf<semantics::ObjectEntityDetails>()};
  return object && object->IsAssumedRank();
}

bool IsAssumedShape(const Symbol &symbol) {
  const Symbol &ultimate{ResolveAssociations(symbol)};
  const auto *object{ultimate.detailsIf<semantics::ObjectEntityDetails>()};
  return object && object->IsAssumedShape() &&
      !semantics::IsAllocatableOrObjectPointer(&ultimate);
}

bool IsDeferredShape(const Symbol &symbol) {
  const Symbol &ultimate{ResolveAssociations(symbol)};
  const auto *object{ultimate.detailsIf<ObjectEntityDetails>()};
  return object && object->CanBeDeferredShape() &&
      semantics::IsAllocatableOrObjectPointer(&ultimate);
}

bool IsFunctionResult(const Symbol &original) {
  const Symbol &symbol{GetAssociationRoot(original)};
  return common::visit(
      common::visitors{
          [](const EntityDetails &x) { return x.isFuncResult(); },
          [](const ObjectEntityDetails &x) { return x.isFuncResult(); },
          [](const ProcEntityDetails &x) { return x.isFuncResult(); },
          [](const auto &) { return false; },
      },
      symbol.details());
}

bool IsKindTypeParameter(const Symbol &symbol) {
  const auto *param{symbol.GetUltimate().detailsIf<TypeParamDetails>()};
  return param && param->attr() == common::TypeParamAttr::Kind;
}

bool IsLenTypeParameter(const Symbol &symbol) {
  const auto *param{symbol.GetUltimate().detailsIf<TypeParamDetails>()};
  return param && param->attr() == common::TypeParamAttr::Len;
}

bool IsExtensibleType(const DerivedTypeSpec *derived) {
  return !IsSequenceOrBindCType(derived) && !IsIsoCType(derived) &&
      !(derived && derived->IsVectorType()) &&
      !(derived &&
          derived->typeSymbol().get<DerivedTypeDetails>().isEnumerationType());
}

bool IsSequenceOrBindCType(const DerivedTypeSpec *derived) {
  return derived &&
      (derived->typeSymbol().attrs().test(Attr::BIND_C) ||
          derived->typeSymbol().get<DerivedTypeDetails>().sequence());
}

static bool IsSameModule(const Scope *x, const Scope *y) {
  if (x == y) {
    return true;
  } else if (x && y) {
    // Allow for a builtin module to be read from distinct paths
    const Symbol *xSym{x->symbol()};
    const Symbol *ySym{y->symbol()};
    if (xSym && ySym && xSym->name() == ySym->name()) {
      const auto *xMod{xSym->detailsIf<ModuleDetails>()};
      const auto *yMod{ySym->detailsIf<ModuleDetails>()};
      if (xMod && yMod) {
        auto xHash{xMod->moduleFileHash()};
        auto yHash{yMod->moduleFileHash()};
        return xHash && yHash && *xHash == *yHash;
      }
    }
  }
  return false;
}

bool IsBuiltinDerivedType(const DerivedTypeSpec *derived, const char *name) {
  if (derived) {
    const auto &symbol{derived->typeSymbol()};
    const Scope &scope{symbol.owner()};
    return symbol.name() == "__builtin_"s + name &&
        IsSameModule(&scope, scope.context().GetBuiltinsScope());
  } else {
    return false;
  }
}

bool IsBuiltinCPtr(const Symbol &symbol) {
  if (const DeclTypeSpec *declType = symbol.GetType()) {
    if (const DerivedTypeSpec *derived = declType->AsDerived()) {
      return IsIsoCType(derived) || IsBuiltinDerivedType(derived, "c_devptr");
    }
  }
  return false;
}

bool IsFromBuiltinModule(const Symbol &symbol) {
  const Scope &scope{symbol.GetUltimate().owner()};
  return IsSameModule(&scope, scope.context().GetBuiltinsScope());
}

bool IsIsoCType(const DerivedTypeSpec *derived) {
  return IsBuiltinDerivedType(derived, "c_ptr") ||
      IsBuiltinDerivedType(derived, "c_funptr");
}

bool IsEventType(const DerivedTypeSpec *derived) {
  return IsBuiltinDerivedType(derived, "event_type");
}

bool IsLockType(const DerivedTypeSpec *derived) {
  return IsBuiltinDerivedType(derived, "lock_type");
}

bool IsNotifyType(const DerivedTypeSpec *derived) {
  return IsBuiltinDerivedType(derived, "notify_type");
}

bool IsIeeeFlagType(const DerivedTypeSpec *derived) {
  return IsBuiltinDerivedType(derived, "ieee_flag_type");
}

bool IsIeeeRoundType(const DerivedTypeSpec *derived) {
  return IsBuiltinDerivedType(derived, "ieee_round_type");
}

bool IsTeamType(const DerivedTypeSpec *derived) {
  return IsBuiltinDerivedType(derived, "team_type");
}

bool IsBadCoarrayType(const DerivedTypeSpec *derived) {
  return IsTeamType(derived) || IsIsoCType(derived);
}

bool IsEventTypeOrLockType(const DerivedTypeSpec *derivedTypeSpec) {
  return IsEventType(derivedTypeSpec) || IsLockType(derivedTypeSpec);
}

int CountLenParameters(const DerivedTypeSpec &type) {
  return llvm::count_if(
      type.parameters(), [](const auto &pair) { return pair.second.isLen(); });
}

int CountNonConstantLenParameters(const DerivedTypeSpec &type) {
  return llvm::count_if(type.parameters(), [](const auto &pair) {
    if (!pair.second.isLen()) {
      return false;
    } else if (const auto &expr{pair.second.GetExplicit()}) {
      return !IsConstantExpr(*expr);
    } else {
      return true;
    }
  });
}

const Symbol &GetUsedModule(const UseDetails &details) {
  return DEREF(details.symbol().owner().symbol());
}

static const Symbol *FindFunctionResult(
    const Symbol &original, UnorderedSymbolSet &seen) {
  const Symbol &root{GetAssociationRoot(original)};
  ;
  if (!seen.insert(root).second) {
    return nullptr; // don't loop
  }
  return common::visit(
      common::visitors{[](const SubprogramDetails &subp) {
                         return subp.isFunction() ? &subp.result() : nullptr;
                       },
          [&](const ProcEntityDetails &proc) {
            const Symbol *iface{proc.procInterface()};
            return iface ? FindFunctionResult(*iface, seen) : nullptr;
          },
          [&](const ProcBindingDetails &binding) {
            return FindFunctionResult(binding.symbol(), seen);
          },
          [](const auto &) -> const Symbol * { return nullptr; }},
      root.details());
}

const Symbol *FindFunctionResult(const Symbol &symbol) {
  UnorderedSymbolSet seen;
  return FindFunctionResult(symbol, seen);
}

// These are here in Evaluate/tools.cpp so that Evaluate can use
// them; they cannot be defined in symbol.h due to the dependence
// on Scope.

bool SymbolSourcePositionCompare::operator()(
    const SymbolRef &x, const SymbolRef &y) const {
  return x->GetSemanticsContext().allCookedSources().Precedes(
      x->name(), y->name());
}
bool SymbolSourcePositionCompare::operator()(
    const MutableSymbolRef &x, const MutableSymbolRef &y) const {
  return x->GetSemanticsContext().allCookedSources().Precedes(
      x->name(), y->name());
}

SemanticsContext &Symbol::GetSemanticsContext() const {
  return DEREF(owner_).context();
}

bool AreTkCompatibleTypes(const DeclTypeSpec *x, const DeclTypeSpec *y) {
  if (x && y) {
    if (auto xDt{evaluate::DynamicType::From(*x)}) {
      if (auto yDt{evaluate::DynamicType::From(*y)}) {
        return xDt->IsTkCompatibleWith(*yDt);
      }
    }
  }
  return false;
}

common::IgnoreTKRSet GetIgnoreTKR(const Symbol &symbol) {
  common::IgnoreTKRSet result;
  if (const auto *object{symbol.detailsIf<ObjectEntityDetails>()}) {
    result = object->ignoreTKR();
    if (const Symbol * ownerSymbol{symbol.owner().symbol()}) {
      if (const auto *ownerSubp{ownerSymbol->detailsIf<SubprogramDetails>()}) {
        if (ownerSubp->defaultIgnoreTKR()) {
          result |= common::ignoreTKRAll;
        }
      }
    }
  }
  return result;
}

std::optional<int> GetDummyArgumentNumber(const Symbol *symbol) {
  if (symbol) {
    if (IsDummy(*symbol)) {
      if (const Symbol * subpSym{symbol->owner().symbol()}) {
        if (const auto *subp{subpSym->detailsIf<SubprogramDetails>()}) {
          int j{0};
          for (const Symbol *dummy : subp->dummyArgs()) {
            if (dummy == symbol) {
              return j;
            }
            ++j;
          }
        }
      }
    }
  }
  return std::nullopt;
}

// Given a symbol that is a SubprogramNameDetails in a submodule, try to
// find its interface definition in its module or ancestor submodule.
const Symbol *FindAncestorModuleProcedure(const Symbol *symInSubmodule) {
  if (symInSubmodule && symInSubmodule->owner().IsSubmodule()) {
    if (const auto *nameDetails{
            symInSubmodule->detailsIf<semantics::SubprogramNameDetails>()};
        nameDetails &&
        nameDetails->kind() == semantics::SubprogramKind::Module) {
      const Symbol *next{symInSubmodule->owner().symbol()};
      while (const Symbol * submodSym{next}) {
        next = nullptr;
        if (const auto *modDetails{
                submodSym->detailsIf<semantics::ModuleDetails>()};
            modDetails && modDetails->isSubmodule() && modDetails->scope()) {
          if (const semantics::Scope & parent{modDetails->scope()->parent()};
              parent.IsSubmodule() || parent.IsModule()) {
            if (auto iter{parent.find(symInSubmodule->name())};
                iter != parent.end()) {
              const Symbol &proc{iter->second->GetUltimate()};
              if (IsProcedure(proc)) {
                return &proc;
              }
            } else if (parent.IsSubmodule()) {
              next = parent.symbol();
            }
          }
        }
      }
    }
  }
  return nullptr;
}

const Symbol &GetCrayPointer(const Symbol &crayPointee) {
  const Symbol *found{nullptr};
  const Symbol &ultimate{crayPointee.GetUltimate()};
  for (const auto &[pointee, pointer] : ultimate.owner().crayPointers()) {
    if (pointee == ultimate.name()) {
      found = &pointer.get();
      break;
    }
  }
  return DEREF(found);
}

} // namespace Fortran::semantics
