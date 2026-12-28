// RUN: %python %S/Inputs/check-odr-check-modes.py %clang_cc1 %s

struct OdrRecord {
#ifdef FIELD_CHANGE
  double field;
#else
  int field;
#endif

#ifdef ALIAS_CHANGE
  using Alias = long;
#else
  using Alias = int;
#endif

#ifdef STATIC_CHANGE
  static constexpr int value = 2;
#else
  static constexpr int value = 1;
#endif

  OdrRecord() {
#ifdef CTOR_CHANGE
    field = 2;
#else
    field = 1;
#endif
  }

  ~OdrRecord() {
#ifdef DTOR_CHANGE
    field = 2;
#else
    field = 1;
#endif
  }

  int method() const {
#ifdef METHOD_CHANGE
    return 2;
#else
    return 1;
#endif
  }
};

enum OdrEnum : int {
#ifdef ENUM_CHANGE
  Value = 2
#else
  Value = 1
#endif
};

#ifdef NESTED_ENUM_CHANGE
#define ENUM_VALUE 2
#else
#define ENUM_VALUE 1
#endif
typedef enum { TypeValue = ENUM_VALUE } EnumAlias;
struct Holder {
  enum { MemberValue = ENUM_VALUE };
  template <class T> friend int hidden(Holder, T) { return ENUM_VALUE; }
  enum Kind { Value = ENUM_VALUE };
};
#undef ENUM_VALUE

#ifdef DELETED_INLINE_CHANGE
inline
#endif
int deleted_function() = delete;

inline int odr_function() {
#ifdef FUNCTION_CHANGE
  return 2;
#else
  return 1;
#endif
}

template <class T> struct OdrTemplate {
  int method() {
#ifdef TEMPLATE_METHOD_CHANGE
    return 2;
#else
    return 1;
#endif
  }
};

// Check primary source definitions even when they do not generate IR.
template <class T> int odr_primary(T) {
#ifdef FUNCTION_CHANGE
  return 2;
#else
  return 1;
#endif
}
template <int N> int odr_primary() { return N; }

#if __cplusplus >= 202002L
consteval int odr_immediate() {
#ifdef FUNCTION_CHANGE
  return 2;
#else
  return 1;
#endif
}
#endif

template <class T> struct OdrOutOfLine {
  int method(int value = 1);
};
template <class T> int OdrOutOfLine<T>::method(int value) {
#ifdef FUNCTION_CHANGE
  return value + 2;
#else
  return value + 1;
#endif
}

#ifdef MACRO_ROOT_CHANGE
#define ODR_MACRO_INIT (2)
#define ODR_MACRO_BODY { return 2; }
#else
#define ODR_MACRO_INIT (1)
#define ODR_MACRO_BODY { return 1; }
#endif

#ifdef MACRO_NESTED_CHANGE
#define ODR_MACRO_EXPR 1 + 3
#else
#define ODR_MACRO_EXPR 1 + 2
#endif

#ifdef MACRO_DECL_CHANGE
#define ODR_MACRO_DECL inline int odr_macro_other = 1;
#else
#define ODR_MACRO_DECL inline int odr_macro_global = 1;
#endif
#ifdef SPELL_MACROS
inline int odr_macro_global = 1;
#else
ODR_MACRO_DECL
#endif

#ifdef BIT_WIDTH_CHANGE
#define ODR_MACRO_WIDTH 16
#elif defined(BIT_WIDTH_EXPR)
#define ODR_MACRO_WIDTH 4 + 4
#else
#define ODR_MACRO_WIDTH 8
#endif

#ifdef MACRO_FIELD_CHANGE
#define ODR_MACRO_TYPE double
#else
#define ODR_MACRO_TYPE int
#endif

struct OdrMacroRecord {
#ifdef OMIT_INITIALIZERS
  int root;
  int nested;
  int reference;
#elif defined(LITERAL_INIT_CHANGE)
  int root = (2);
  int nested = (1 + 3);
  int reference = odr_macro_global + 1;
#elif defined(SPELL_MACROS)
  int root = (1);
  int nested = (1 + 2);
  int reference = odr_macro_global;
#else
  int root = ODR_MACRO_INIT;
  int nested = (ODR_MACRO_EXPR);
  // Hash a different macro-origin declaration reference, not its initializer.
#ifdef MACRO_DECL_CHANGE
  int reference = odr_macro_other;
#else
  int reference = odr_macro_global;
#endif
#endif
#ifdef SPELL_MACROS
  int field;
  unsigned bits : 8;
#else
  ODR_MACRO_TYPE field;
  unsigned bits : ODR_MACRO_WIDTH;
#endif
  char tail;
};

#ifdef SPELL_MACROS
inline int odr_macro_function() { return 1; }
#else
inline int odr_macro_function() ODR_MACRO_BODY
#endif

int use() {
  OdrRecord record;
  OdrMacroRecord macro;
  return record.method() + odr_function() + OdrTemplate<int>().method() +
         OdrOutOfLine<int>().method() +
#if __cplusplus >= 202002L
         odr_immediate() +
#endif
         macro.root + macro.nested + macro.reference + odr_macro_function();
}
