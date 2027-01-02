// Like libc++ and libstdc++, allocate through __builtin_operator_new.
#pragma clang system_header

namespace std {
typedef decltype(sizeof(0)) size_t;

template <class T> struct allocator {
  T *allocate(size_t n) {
    return static_cast<T *>(__builtin_operator_new(n * sizeof(T)));
  }
  void deallocate(T *p, size_t) { __builtin_operator_delete(p); }
};

template <class T> class vector {
  T *b = nullptr, *e = nullptr, *cap = nullptr;
  allocator<T> a;

public:
  ~vector() {
    if (b)
      a.deallocate(b, capacity());
  }
  T *begin() { return b; }
  T *end() { return e; }
  size_t size() const { return e - b; }
  size_t capacity() const { return cap - b; }
  T &operator[](size_t i) { return b[i]; }
  void reserve(size_t n) {
    if (n <= capacity())
      return;
    T *nb = a.allocate(n);
    size_t s = size();
    for (size_t i = 0; i < s; ++i)
      nb[i] = b[i];
    if (b)
      a.deallocate(b, capacity());
    b = nb;
    e = nb + s;
    cap = nb + n;
  }
  void push_back(const T &v) {
    if (e == cap)
      reserve(size() ? 2 * size() : 1);
    *e++ = v;
  }
};
} // namespace std
