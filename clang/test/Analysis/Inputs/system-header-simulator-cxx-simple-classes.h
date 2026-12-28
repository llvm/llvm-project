#pragma clang system_header

namespace std {
template <class T> class initializer_list {
public:
  const T *begin() const { return nullptr; }
  int get() const { return 42; }
};

inline namespace __1 {
template <class T, unsigned N> class array {
public:
  T *begin() { return nullptr; }
  int get() const { return 42; }
};

template <class CharT> class basic_string_view {
public:
  const CharT *begin() const { return nullptr; }
  int get() const { return 42; }
};

template <class T> class span {
public:
  T *begin() const { return nullptr; }
  int get() const { return 42; }
  int deref(int *p) const { return *p; } // #span_deref
};

template <class T> class vector {
public:
  T *begin() const { return nullptr; }
  int get() const { return 42; }
  int deref(int *p) const { return *p; } // #vector_deref
};
} // namespace __1
} // namespace std

namespace mylib {
template <class T> class span {
public:
  T *begin() const { return nullptr; }
  int get() const { return 42; }
  int deref(int *p) const { return *p; } // #mylib_deref
};
} // namespace mylib
