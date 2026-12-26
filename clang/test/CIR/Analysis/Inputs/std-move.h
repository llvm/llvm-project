// The std::move of the use-after-move tests.
namespace std {
template <class T> struct remove_reference { using type = T; };
template <class T> struct remove_reference<T &> { using type = T; };
template <class T>
constexpr typename remove_reference<T>::type &&move(T &&t) noexcept {
  return static_cast<typename remove_reference<T>::type &&>(t);
}
} // namespace std

struct Item {
  int value;
  Item() noexcept;
  Item(const Item &);
  Item(Item &&) noexcept;
  Item &operator=(const Item &);
  Item &operator=(Item &&) noexcept;
  ~Item();
  int get() const;
  bool inspect() const;
  void modify();
};

struct Packet {
  Item payload, backup;
};
