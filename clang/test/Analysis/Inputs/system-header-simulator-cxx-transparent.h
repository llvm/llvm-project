#pragma clang system_header

namespace std {
inline namespace __1 {
template <class T> class span {
public:
  T *begin() const { return nullptr; }
  int get() const { return 42; }
};

template <class T> class vector {
public:
  T *begin() const { return nullptr; }
  int get() const { return 42; }
};
} // namespace __1
} // namespace std

namespace mylib {
template <class T> class span {
public:
  T *begin() const { return nullptr; }
  int get() const { return 42; }
};
} // namespace mylib
