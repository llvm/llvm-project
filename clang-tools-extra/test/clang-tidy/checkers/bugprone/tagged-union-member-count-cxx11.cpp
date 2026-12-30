// RUN: %check_clang_tidy -std=c++11-or-later %s bugprone-tagged-union-member-count %t

template <typename T>
struct TemplateWithOutOfLineEnum {
  enum class Tag : int;
};

template <typename T>
enum class TemplateWithOutOfLineEnum<T>::Tag : int { A, B };

// CHECK-MESSAGES: :[[@LINE+1]]:8: warning: tagged union has more data members (3) than tags (2)
struct OutOfLineEnumWithTooFewTags {
  TemplateWithOutOfLineEnum<int>::Tag Kind;
  union { int I; float F; char C; } Data;
};

struct OutOfLineEnumWithMatchingCounts { // No warnings expected
  TemplateWithOutOfLineEnum<int>::Tag Kind;
  union { int I; float F; } Data;
};
