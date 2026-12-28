#pragma clang system_header

namespace std {
// Like libc++.
inline namespace __1 {
typedef __typeof__(sizeof(int)) size_t;

inline constexpr size_t dynamic_extent = static_cast<size_t>(-1);

struct random_access_iterator_tag {};

// Like real span iterators, this looks like a container to the analyzer.
template <class Ptr> class __wrap_iter {
public:
  using iterator_category = random_access_iterator_tag;

  constexpr explicit __wrap_iter(Ptr p) : p_(p) {}
  constexpr decltype(*Ptr()) operator*() const { return *p_; }
  constexpr __wrap_iter &operator++() {
    ++p_;
    return *this;
  }
  constexpr bool operator!=(const __wrap_iter &other) const {
    return p_ != other.p_;
  }

private:
  Ptr p_;
};

template <class T, size_t Extent = dynamic_extent> class span {
public:
  using element_type = T;
  using size_type = size_t;
  using pointer = T *;
  using reference = T &;
  using iterator = __wrap_iter<pointer>;

  constexpr span(pointer p, size_type n) : data_(p), size_(n) {}

  constexpr reference operator[](size_type idx) const { return data_[idx]; }
  constexpr reference front() const { return *data_; }
  constexpr pointer data() const { return data_; }
  constexpr size_type size() const { return size_; }
  constexpr iterator begin() const { return iterator(data()); }
  constexpr iterator end() const { return iterator(data() + size()); }

private:
  pointer data_;
  size_type size_;
};
} // namespace __1
} // namespace std
