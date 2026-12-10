#include "../../../lib/AST/ByteCode/Context.h"
#include "../../../lib/AST/ByteCode/Descriptor.h"
#include "../../../lib/AST/ByteCode/Integral.h"
#include "../../../lib/AST/ByteCode/Program.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/Decl.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"
#include "clang/ASTMatchers/ASTMatchers.h"
#include "clang/Tooling/Tooling.h"
#include "gtest/gtest.h"

using namespace clang;
using namespace clang::interp;
using namespace clang::ast_matchers;

TEST(Pointer, TypesRecord) {
  constexpr char Code[] = "struct A { bool a; bool b; };\n"
                          "constexpr A arr[3][2] = {\n"
                          "  {{ false, false }, {false, true} },\n"
                          "  {{ false, false }, {false, true} },\n"
                          "  {{ false, false }, {false, true} },\n"
                          "};\n";

  auto AST = tooling::buildASTFromCodeWithArgs(
      Code, {"-fexperimental-new-constant-interpreter"});
  ASTContext &ASTCtx = AST->getASTContext();
  const VarDecl *D =
      selectFirst<VarDecl>("arr", match(varDecl().bind("arr"), ASTCtx));
  ASSERT_NE(D, nullptr);

  const auto &Ctx = AST->getASTContext().getInterpContext();
  Program &Prog = Ctx.getProgram();
  // Global is registered.
  ASSERT_TRUE(Prog.getGlobal(D));

  // Get a Pointer to the global.
  const Pointer &GlobalPtr = Prog.getPtrGlobal(*Prog.getGlobal(D));

  // Type of the global ptr should be A[][]
  {
    QualType T = GlobalPtr.getType();
    ASSERT_TRUE(T->isArrayType());
    const auto *ArrTy = cast<ConstantArrayType>(T->getAsArrayTypeUnsafe());
    ASSERT_NE(ArrTy, nullptr);
    ASSERT_EQ(ArrTy->getZExtSize(), (uint64_t)3);

    QualType ElemTy = ArrTy->getElementType();
    const auto *ElemArrTy =
        cast<ConstantArrayType>(ElemTy->getAsArrayTypeUnsafe());
    ASSERT_NE(ElemArrTy, nullptr);
    ASSERT_EQ(ElemArrTy->getZExtSize(), (uint64_t)2);
  }

  // This is still A[][] because we didn't narrow().
  {
    Pointer Elem = GlobalPtr.atIndex(0);
    QualType T = Elem.getType();
    const auto *ArrTy = cast<ConstantArrayType>(T->getAsArrayTypeUnsafe());
    ASSERT_NE(ArrTy, nullptr);
    ASSERT_EQ(ArrTy->getZExtSize(), (uint64_t)3);

    QualType ElemTy = ArrTy->getElementType();
    const auto *ElemArrTy =
        cast<ConstantArrayType>(ElemTy->getAsArrayTypeUnsafe());
    ASSERT_NE(ElemArrTy, nullptr);
    ASSERT_EQ(ElemArrTy->getZExtSize(), (uint64_t)2);
  }

  // Now with narrow(). This is just A[2], the type of the first element.
  {
    Pointer Elem = GlobalPtr.atIndex(0).narrow();
    ASSERT_TRUE(Elem.isIndexZero());
    QualType T = Elem.getType();
    const auto *ArrTy = cast<ConstantArrayType>(T->getAsArrayTypeUnsafe());
    ASSERT_NE(ArrTy, nullptr);
    ASSERT_EQ(ArrTy->getZExtSize(), (uint64_t)2);
  }

  // Same with element 1.
  {
    Pointer Elem = GlobalPtr.atIndex(1).narrow();
    QualType T = Elem.getType();
    const auto *ArrTy = cast<ConstantArrayType>(T->getAsArrayTypeUnsafe());
    ASSERT_NE(ArrTy, nullptr);
    ASSERT_EQ(ArrTy->getZExtSize(), (uint64_t)2);
  }
  // And 2.
  {
    Pointer Elem = GlobalPtr.atIndex(2).narrow();
    QualType T = Elem.getType();
    const auto *ArrTy = cast<ConstantArrayType>(T->getAsArrayTypeUnsafe());
    ASSERT_NE(ArrTy, nullptr);
    ASSERT_EQ(ArrTy->getZExtSize(), (uint64_t)2);
  }

  // This is arr[I][0], but we didn't narrow() at the end so the type is that of
  // arr[I].
  {
    for (unsigned I = 0; I != 3; ++I) {
      Pointer Elem = GlobalPtr.atIndex(I).narrow().atIndex(0);
      QualType T = Elem.getType();
      const auto *ArrTy = cast<ConstantArrayType>(T->getAsArrayTypeUnsafe());
      ASSERT_NE(ArrTy, nullptr);
      ASSERT_EQ(ArrTy->getZExtSize(), (uint64_t)2);
    }
  }
  // Now WITH a narrow, the type should be just A.
  {
    for (unsigned I = 0; I != 3; ++I) {
      for (unsigned J = 0; J != 2; ++J) {
        Pointer Elem = GlobalPtr.atIndex(I).narrow().atIndex(J).narrow();
        QualType T = Elem.getType();
        ASSERT_TRUE(T->isRecordType());
      }
    }
  }

  // Same as the above, but we expand() again to undo the last narrow.
  // The type should therefore be A[].
  {
    for (unsigned I = 0; I != 3; ++I) {
      for (unsigned J = 0; J != 2; ++J) {
        Pointer Elem =
            GlobalPtr.atIndex(I).narrow().atIndex(J).narrow().expand();
        QualType T = Elem.getType();
        const auto *ArrTy = cast<ConstantArrayType>(T->getAsArrayTypeUnsafe());
        ASSERT_NE(ArrTy, nullptr);
        ASSERT_EQ(ArrTy->getZExtSize(), (uint64_t)2);
      }
    }
  }

  // Check narrow/expand invariants.
  {
    for (unsigned I = 0; I != 3; ++I) {
      for (unsigned J = 0; J != 2; ++J) {
        ASSERT_EQ(GlobalPtr.atIndex(I).narrow().atIndex(J),
                  GlobalPtr.atIndex(I).narrow().atIndex(J).narrow().expand());
        ASSERT_EQ(GlobalPtr.atIndex(I).narrow().atIndex(J), GlobalPtr.atIndex(I)
                                                                .narrow()
                                                                .atIndex(J)
                                                                .narrow()
                                                                .expand()
                                                                .expand());
        ASSERT_EQ(GlobalPtr.atIndex(I), GlobalPtr.atIndex(I).narrow().expand());
        ASSERT_EQ(GlobalPtr.atIndex(I),
                  GlobalPtr.atIndex(I).narrow().expand().expand());
        ASSERT_EQ(GlobalPtr.atIndex(I).atIndex(1), GlobalPtr.atIndex(1));
      }
    }
  }

  // getIndex()
  {
    // First dimension.
    ASSERT_EQ(GlobalPtr.atIndex(0).getIndex(), 0);
    ASSERT_TRUE(GlobalPtr.atIndex(0).isIndexZero());
    ASSERT_EQ(GlobalPtr.atIndex(1).getIndex(), 1);
    ASSERT_EQ(GlobalPtr.atIndex(2).getIndex(), 2);

    // First dimension, with narrow().
    ASSERT_EQ(GlobalPtr.atIndex(0).narrow().getIndex(), 0);
    ASSERT_TRUE(GlobalPtr.atIndex(0).narrow().isIndexZero());
    ASSERT_EQ(GlobalPtr.atIndex(1).narrow().getIndex(), 0);
    ASSERT_TRUE(GlobalPtr.atIndex(1).narrow().isIndexZero());
    ASSERT_EQ(GlobalPtr.atIndex(2).narrow().getIndex(), 0);
    ASSERT_TRUE(GlobalPtr.atIndex(2).narrow().isIndexZero());

    // Second dimension.
    ASSERT_EQ(GlobalPtr.atIndex(0).narrow().atIndex(0).getIndex(), 0);
    ASSERT_EQ(GlobalPtr.atIndex(0).narrow().atIndex(1).getIndex(), 1);
    ASSERT_EQ(GlobalPtr.atIndex(1).narrow().atIndex(0).getIndex(), 0);
    ASSERT_EQ(GlobalPtr.atIndex(1).narrow().atIndex(1).getIndex(), 1);
    ASSERT_EQ(GlobalPtr.atIndex(2).narrow().atIndex(0).getIndex(), 0);
    ASSERT_EQ(GlobalPtr.atIndex(2).narrow().atIndex(1).getIndex(), 1);

    // Second dimension, with narrow().
    ASSERT_EQ(GlobalPtr.atIndex(0).narrow().atIndex(0).narrow().getIndex(), 0);
    ASSERT_EQ(GlobalPtr.atIndex(0).narrow().atIndex(1).narrow().getIndex(), 0);
    ASSERT_EQ(GlobalPtr.atIndex(1).narrow().atIndex(0).narrow().getIndex(), 0);
    ASSERT_EQ(GlobalPtr.atIndex(1).narrow().atIndex(1).narrow().getIndex(), 0);
    ASSERT_EQ(GlobalPtr.atIndex(2).narrow().atIndex(0).narrow().getIndex(), 0);
    ASSERT_EQ(GlobalPtr.atIndex(2).narrow().atIndex(1).narrow().getIndex(), 0);
  }
}

TEST(Pointer, TypesPrimitive) {
  constexpr char Code[] = "constexpr int arr[3][2] = {\n"
                          " { 1, 2 },\n"
                          " { 3, 4 },\n"
                          " { 5, 6 },\n"
                          "};\n";

  auto AST = tooling::buildASTFromCodeWithArgs(
      Code, {"-fexperimental-new-constant-interpreter"});
  ASTContext &ASTCtx = AST->getASTContext();
  const VarDecl *D =
      selectFirst<VarDecl>("arr", match(varDecl().bind("arr"), ASTCtx));
  ASSERT_NE(D, nullptr);

  const auto &Ctx = AST->getASTContext().getInterpContext();
  Program &Prog = Ctx.getProgram();
  // Global is registered.
  ASSERT_TRUE(Prog.getGlobal(D));

  // Get a Pointer to the global.
  const Pointer &GlobalPtr = Prog.getPtrGlobal(*Prog.getGlobal(D));

  // Type of the global ptr should be int[3][2].
  {
    QualType T = GlobalPtr.getType();
    ASSERT_TRUE(T->isArrayType());
    const auto *ArrTy = cast<ConstantArrayType>(T->getAsArrayTypeUnsafe());
    ASSERT_NE(ArrTy, nullptr);
    ASSERT_EQ(ArrTy->getZExtSize(), (uint64_t)3);

    QualType ElemTy = ArrTy->getElementType();
    const auto *ElemArrTy =
        cast<ConstantArrayType>(ElemTy->getAsArrayTypeUnsafe());
    ASSERT_NE(ElemArrTy, nullptr);
    ASSERT_EQ(ElemArrTy->getZExtSize(), (uint64_t)2);
  }

  // Type of the elements of the first dimension should be int[2].
  {
    for (unsigned I = 0; I != 3; ++I) {
      Pointer Elem = GlobalPtr.atIndex(I).narrow();
      QualType T = Elem.getType();
      const auto *ArrTy = cast<ConstantArrayType>(T->getAsArrayTypeUnsafe());
      ASSERT_NE(ArrTy, nullptr);
      ASSERT_EQ(ArrTy->getZExtSize(), (uint64_t)2);
    }
  }

  // Inner dimension is just int.
  {
    for (unsigned I = 0; I != 3; ++I) {
      for (unsigned J = 0; J != 2; ++J) {
        Pointer Elem = GlobalPtr.atIndex(I).narrow().atIndex(J);
        QualType T = Elem.getType();
        ASSERT_TRUE(T->isIntegerType());
      }
    }
  }

  {
    // First dimension.
    ASSERT_EQ(GlobalPtr.atIndex(0).getIndex(), 0);
    ASSERT_EQ(GlobalPtr.atIndex(1).getIndex(), 1);
    ASSERT_EQ(GlobalPtr.atIndex(2).getIndex(), 2);

    // First dimension, with narrow().
    ASSERT_EQ(GlobalPtr.atIndex(0).narrow().getIndex(), 0);
    ASSERT_EQ(GlobalPtr.atIndex(1).narrow().getIndex(), 0);
    ASSERT_EQ(GlobalPtr.atIndex(2).narrow().getIndex(), 0);

    // Second dimension.
    ASSERT_EQ(GlobalPtr.atIndex(0).narrow().atIndex(0).getIndex(), 0);
    ASSERT_EQ(GlobalPtr.atIndex(0).narrow().atIndex(1).getIndex(), 1);
    ASSERT_EQ(GlobalPtr.atIndex(1).narrow().atIndex(0).getIndex(), 0);
    ASSERT_EQ(GlobalPtr.atIndex(1).narrow().atIndex(1).getIndex(), 1);
    ASSERT_EQ(GlobalPtr.atIndex(2).narrow().atIndex(0).getIndex(), 0);
    ASSERT_EQ(GlobalPtr.atIndex(2).narrow().atIndex(1).getIndex(), 1);
  }

  {
    // narrow() does not affect pointers into primitive arrays.
    ASSERT_EQ(GlobalPtr.atIndex(0).narrow().atIndex(1),
              GlobalPtr.atIndex(0).narrow().atIndex(1).narrow());
    ASSERT_EQ(GlobalPtr.atIndex(0).narrow().atIndex(1),
              GlobalPtr.atIndex(0).narrow().atIndex(1).expand());

    ASSERT_EQ(GlobalPtr.atIndex(0).narrow(),
              GlobalPtr.atIndex(0).narrow().atIndex(1).getArray());

    ASSERT_EQ(GlobalPtr, GlobalPtr.atIndex(2).getArray());
    ASSERT_EQ(GlobalPtr, GlobalPtr.atIndex(2).narrow().expand().getArray());
  }
}

TEST(Pointer, Strings) {
  constexpr char Code[] = "constexpr const char *str1 = \"foobar\";\n"
                          "constexpr const auto *str2 = L\"foobar\";\n"
                          "constexpr const auto *c = &L\"foobar\"[5];\n"
                          "constexpr const auto *str3 = \"\";\n";
  auto AST = tooling::buildASTFromCodeWithArgs(
      Code, {"-fexperimental-new-constant-interpreter"});
  ASTContext &ASTCtx = AST->getASTContext();
  const VarDecl *D =
      match(varDecl(hasGlobalStorage(), hasName("str1")).bind("str1"),
            ASTCtx)[0]
          .getNodeAs<VarDecl>("str1");
  ASSERT_NE(D, nullptr);

  auto getWCharWidth = [&ASTCtx]() -> unsigned {
    return ASTCtx.getTargetInfo().getWCharWidth() / 8;
  };

  const auto &Ctx = AST->getASTContext().getInterpContext();
  Program &Prog = Ctx.getProgram();
  ASSERT_TRUE(Prog.getGlobal(D));

  Pointer GlobalPtr = Prog.getPtrGlobal(*Prog.getGlobal(D));
  ASSERT_TRUE(GlobalPtr.isBlockPointer());
  ASSERT_TRUE(GlobalPtr.isIndexZero());
  ASSERT_TRUE(GlobalPtr.getFieldDesc()->getPrimType() == PT_Ptr);

  Pointer Pointee = GlobalPtr.load<Pointer>();
  ASSERT_TRUE(Pointee.isStringPointer());
  ASSERT_EQ(Pointee.getNumElems(), 7u);
  ASSERT_EQ(Pointee.elemSize(), 1u);
  ASSERT_EQ(Pointee.atIndex(3).getIndex(), 3u);
  ASSERT_EQ(Pointee.atIndex(7).getIndex(), 7u);
  ASSERT_TRUE(Pointee.atIndex(7).isOnePastEnd());
  ASSERT_TRUE(Pointee.atIndex(7).isPastEnd());

  D = match(varDecl(hasGlobalStorage(), hasName("str2")).bind("str2"),
            ASTCtx)[0]
          .getNodeAs<VarDecl>("str2");
  ASSERT_NE(D, nullptr);
  GlobalPtr = Prog.getPtrGlobal(*Prog.getGlobal(D));
  ASSERT_TRUE(GlobalPtr.isBlockPointer());
  ASSERT_TRUE(GlobalPtr.getFieldDesc()->getPrimType() == PT_Ptr);

  Pointee = GlobalPtr.load<Pointer>();
  ASSERT_TRUE(Pointee.isStringPointer());
  ASSERT_EQ(Pointee.getNumElems(), 7u);
  ASSERT_EQ(Pointee.elemSize(), getWCharWidth());

  D = match(varDecl(hasGlobalStorage(), hasName("c")).bind("c"), ASTCtx)[0]
          .getNodeAs<VarDecl>("c");
  ASSERT_NE(D, nullptr);
  GlobalPtr = Prog.getPtrGlobal(*Prog.getGlobal(D));
  ASSERT_TRUE(GlobalPtr.isBlockPointer());
  ASSERT_TRUE(GlobalPtr.getFieldDesc()->getPrimType() == PT_Ptr);

  Pointee = GlobalPtr.load<Pointer>();
  ASSERT_TRUE(Pointee.isStringPointer());
  ASSERT_EQ(Pointee.getNumElems(), 7u);
  ASSERT_EQ(Pointee.elemSize(), getWCharWidth());
  ASSERT_EQ(Pointee.getIndex(), 5u);
  APValue APV = Pointee.toAPValue(ASTCtx);
  ASSERT_TRUE(APV.isLValue());
  ASSERT_FALSE(APV.isLValueOnePastTheEnd());
  ASSERT_EQ(APV.getLValueOffset().getQuantity(), 5u * getWCharWidth());
  ASSERT_TRUE(APV.hasLValuePath());
  const auto &Path = APV.getLValuePath();
  ASSERT_EQ(Path.size(), 1u);
  ASSERT_EQ(Path[0].getAsArrayIndex(), 5u);

  D = match(varDecl(hasGlobalStorage(), hasName("str3")).bind("str3"),
            ASTCtx)[0]
          .getNodeAs<VarDecl>("str3");
  ASSERT_NE(D, nullptr);
  GlobalPtr = Prog.getPtrGlobal(*Prog.getGlobal(D));
  ASSERT_TRUE(GlobalPtr.isBlockPointer());
  ASSERT_TRUE(GlobalPtr.getFieldDesc()->getPrimType() == PT_Ptr);

  Pointee = GlobalPtr.load<Pointer>();
  ASSERT_EQ(Pointee.getNumElems(), 1u);
  ASSERT_EQ(Pointee.atIndex(0).getIndex(), 0u);
  ASSERT_FALSE(Pointee.atIndex(0).isOnePastEnd());
  ASSERT_FALSE(Pointee.atIndex(0).isPastEnd());
  ASSERT_TRUE(Pointee.atIndex(1).isOnePastEnd());
  ASSERT_TRUE(Pointee.atIndex(1).isPastEnd());
}
