
namespace __gnu_cxx {
template <typename T>
struct basic_iterator {
  basic_iterator operator++();
  basic_iterator operator++(int);
  basic_iterator operator--();
  basic_iterator operator--(int);
  basic_iterator operator+(int);
  basic_iterator operator-(int);
  T& operator*() const;
  T* operator->() const;
};

template<typename T>
bool operator==(basic_iterator<T>, basic_iterator<T>);
template<typename T>
bool operator!=(basic_iterator<T>, basic_iterator<T>);
template<typename T>
basic_iterator<T> operator+(int, basic_iterator<T>);
template<typename T>
basic_iterator<T> operator-(int, basic_iterator<T>);
}

namespace std {
template<typename T> struct remove_reference       { typedef T type; };
template<typename T> struct remove_reference<T &>  { typedef T type; };
template<typename T> struct remove_reference<T &&> { typedef T type; };

template< class InputIt, class T >
InputIt find( InputIt first, InputIt last, const T& value );

template< class ForwardIt1, class ForwardIt2 >
ForwardIt1 search( ForwardIt1 first, ForwardIt1 last,
                   ForwardIt2 s_first, ForwardIt2 s_last );

template<typename T>
typename remove_reference<T>::type &&move(T &&t) noexcept;

template<typename T>
T &&forward(typename remove_reference<T>::type &t) noexcept;

template <typename C>
auto data(const C &c) -> decltype(c.data());

template <typename C>
auto begin(C &c) -> decltype(c.begin());
template <typename C>
auto end(C &c) -> decltype(c.end());

template<typename T, int N>
T *begin(T (&array)[N]);

using size_t = decltype(sizeof(0));
using nullptr_t = decltype(nullptr);
enum class align_val_t : size_t {};
struct nothrow_t {};
extern const nothrow_t nothrow;

template<typename T>
struct initializer_list {
  const T* ptr; size_t sz;
};
template<typename T> class allocator {};

template <typename Iterator>
struct reverse_iterator {
  reverse_iterator operator++();
  reverse_iterator operator++(int);
  reverse_iterator operator--();
  reverse_iterator operator--(int);
  reverse_iterator operator+(int) const;
  reverse_iterator operator-(int) const;
  decltype(*Iterator()) operator*() const;
};

template <typename Iterator>
reverse_iterator<Iterator> operator+(int, reverse_iterator<Iterator>);
template <typename Iterator>
reverse_iterator<Iterator> operator-(int, reverse_iterator<Iterator>);

template <typename T, typename Alloc = allocator<T>>
struct vector {
  using value_type = T;
  using iterator = __gnu_cxx::basic_iterator<T>;
  using const_iterator = __gnu_cxx::basic_iterator<const T>;
  using reverse_iterator = std::reverse_iterator<iterator>;
  using const_reverse_iterator = std::reverse_iterator<const_iterator>;
  iterator begin();
  iterator end();
  const_iterator cbegin() const;
  const_iterator cend() const;
  reverse_iterator rbegin();
  reverse_iterator rend();
  const_reverse_iterator crbegin() const;
  const_reverse_iterator crend() const;
  const T *data() const;
  vector();
  ~vector();
  vector(initializer_list<T> __l,
         const Alloc& alloc = Alloc());

  template<typename InputIterator>
	vector(InputIterator first, InputIterator __last);

  T& operator[](unsigned);

  T &  at(int n) &;
  T && at(int n) &&;

  void push_back(const T&);
  void push_back(T&&);
  template <typename... Args>
  T& emplace_back(Args&&...);
  template <typename... Args>
  iterator emplace(const_iterator, Args&&...);
  const T& back() const;
  void pop_back();
  iterator insert(iterator, T&&);
  void resize(size_t);
  void erase(iterator);
  void clear();
};

template<class T>
void swap( T& a, T& b );

struct piecewise_construct_t {};
inline constexpr piecewise_construct_t piecewise_construct{};

template<typename A, typename B>
struct pair {
  using first_type = A;
  using second_type = B;
  A first;
  B second;
  pair() = default;
  pair(const pair&) = default;
  pair(pair&&) = default;
  pair& operator=(const pair&) = default;
  pair& operator=(pair&&) = default;
  pair(const A&, const B&);
  template<typename U, typename V>
  pair(U&&, V&&);
  template<typename U, typename V>
  pair(pair<U, V>&&);
  template<typename T1, typename T2>
  pair(piecewise_construct_t, T1&&, T2&&);
};

template<typename... Ts>
struct tuple {
  tuple() = default;
  tuple(const tuple&) = default;
  tuple(tuple&&) = default;
  tuple& operator=(const tuple&) = default;
  tuple& operator=(tuple&&) = default;
  template<typename... Us>
  tuple(Us&&...);
  template<typename... Us>
  tuple(tuple<Us...>&&);
};

template<class Key,class T>
struct flat_map {
  using key_type = Key;
  using mapped_type = T;
  using value_type = std::pair<Key, T>;
  using iterator = __gnu_cxx::basic_iterator<std::pair<const Key, T>>;
  T& operator[](const Key& key);
  iterator begin();
  iterator end();
  iterator find(const Key& key);
  iterator erase(iterator);
};

template<class Key,class T>
struct unordered_map {
  using key_type = Key;
  using mapped_type = T;
  using value_type = std::pair<const Key, T>;
  using iterator = __gnu_cxx::basic_iterator<std::pair<const Key, T>>;
  T& operator[](const Key& key);
  iterator begin();
  iterator end();
  iterator find(const Key& key);
  template <class... Args>
  void emplace(Args&&... args);
  template <class... Args>
  void try_emplace(const Key& key, Args&&... args);
  template <class... Args>
  void try_emplace(Key&& key, Args&&... args);
  iterator erase(iterator);
};

template<class Key>
struct set {
  using key_type = Key;
  using value_type = Key;
  using iterator = __gnu_cxx::basic_iterator<const Key>;
  iterator begin();
  iterator end();
  void insert(const Key& key);
  template <class K>
  void insert(K&& key);
  template <class... Args>
  void emplace(Args&&... args);
  iterator erase(iterator);
  void extract(iterator);
  void clear();
};

template<class Key>
struct multiset {
  using key_type = Key;
  using value_type = Key;
  using iterator = __gnu_cxx::basic_iterator<const Key>;
  iterator begin();
  iterator end();
  void insert(const Key& key);
  void clear();
};

template<class Key, class T>
struct map {
  using key_type = Key;
  using mapped_type = T;
  using value_type = std::pair<const Key, T>;
  using iterator = __gnu_cxx::basic_iterator<std::pair<const Key, T>>;
  T& operator[](const Key& key);
  template <class K>
  T& operator[](K&& key);
  iterator begin();
  iterator end();
  void insert(const std::pair<const Key, T>& value);
  template<class... Args>
  void emplace(Args&&... args);
  template<class... Args>
  iterator emplace_hint(iterator, Args&&... args);
  template<class... Args>
  void try_emplace(const Key& key, Args&&... args);
  template<class... Args>
  void try_emplace(Key&& key, Args&&... args);
  template<class... Args>
  iterator try_emplace(iterator, const Key& key, Args&&... args);
  template<class... Args>
  iterator try_emplace(iterator, Key&& key, Args&&... args);
  template<class M>
  void insert_or_assign(const Key& key, M&& obj);
  template<class M>
  void insert_or_assign(Key&& key, M&& obj);
  template<class M>
  iterator insert_or_assign(iterator, const Key& key, M&& obj);
  template<class M>
  iterator insert_or_assign(iterator, Key&& key, M&& obj);
  iterator erase(iterator);
  void clear();
};

template <typename T>
struct deque {
  using value_type = T;
  template <typename... Args>
  T& emplace_front(Args&&...);
  template <typename... Args>
  T& emplace_back(Args&&...);
};

template <typename T>
struct forward_list {
  using value_type = T;
  using const_iterator = __gnu_cxx::basic_iterator<const T>;
  const_iterator cbefore_begin() const;
  template <typename... Args>
  void emplace_after(const_iterator, Args&&...);
};

template<class Key, class T>
struct multimap {
  using key_type = Key;
  using mapped_type = T;
  using value_type = std::pair<const Key, T>;
  using iterator = __gnu_cxx::basic_iterator<std::pair<const Key, T>>;
  iterator begin();
  iterator end();
  void insert(const std::pair<const Key, T>& value);
  void clear();
};

template<typename T>
struct basic_string_view {
  basic_string_view();
  basic_string_view(const T *);
  const T *begin() const;
  const T *data() const;
  int size() const;
};
using string_view = basic_string_view<char>;

template <typename T>
basic_string_view<T>::basic_string_view(const T *) {}

template<typename T>
struct span {
  span();
  span(const vector<T>&);
};

template<class _Mystr> struct iter {
    iter& operator-=(int);

    iter operator-(int _Off) const {
        iter _Tmp = *this;
        return _Tmp -= _Off;
    }
};

template<typename T>
struct basic_string {
  using value_type = T;
  basic_string();
  basic_string(const basic_string<T> &);
  basic_string(basic_string<T> &&);
  basic_string(const T *);
  ~basic_string();
  basic_string& operator=(const basic_string&);
  basic_string& operator+=(const basic_string&);
  basic_string& operator+=(const T*);
  void push_back(T);

  template<class StringViewLike> basic_string& insert(size_t index, const StringViewLike&);

  void clear();
  const T *c_str() const;
  operator basic_string_view<T> () const;
  using const_iterator = iter<T>;
  const T *data() const;
};
using string = basic_string<char>;

template<typename T>
struct unique_ptr {
  unique_ptr();
  explicit unique_ptr(T*);
  unique_ptr(unique_ptr<T>&&);
  unique_ptr& operator=(unique_ptr<T>&&);
  unique_ptr& operator=(std::nullptr_t);
  void reset();
  ~unique_ptr();
  T* release();
  T &operator*();
  T *operator->();
  T *get() const;
};

template<typename T, typename... Args>
unique_ptr<T> make_unique(Args&&... args) {
  return unique_ptr<T>(new T(args...));
}

template <class T>
void destroy_at(T *);

template<typename T>
struct shared_ptr {
  shared_ptr();
  explicit shared_ptr(T*);
  shared_ptr(const shared_ptr<T>&);
  shared_ptr(shared_ptr<T>&&);
  
  template<typename U>
  shared_ptr(unique_ptr<U>&& up) : ptr_(up.get()) { up.release(); }

  ~shared_ptr();
  T &operator*();
  T *operator->();
  T *get() const;
  T* ptr_;
};

struct in_place_t {};
inline constexpr in_place_t in_place{};

template<typename T>
struct optional {
  using value_type = T;
  optional();
  optional(const optional&) = default;
  optional(optional&&) = default;
  optional& operator=(const optional&) = default;
  optional& operator=(optional&&) = default;
  optional(const T&);

  ~optional();

  template<typename U = T>
  optional(U&& t);

  template<typename U>
  optional(optional<U>&& __t);

  template<typename... Args>
  explicit optional(in_place_t, Args&&...);

  template<typename... Args>
  T& emplace(Args&&...);

  T *operator->();
  T &operator*() &;
  T &&operator*() &&;
  T &value() &;
  T &&value() &&;
};
template<typename T>
optional<__decay(T)> make_optional(T&&);


template<typename T>
struct stack {
  using value_type = T;
  T &top();
  template <typename... Args>
  void emplace(Args&&...);
};

template<typename T>
struct queue {
  using value_type = T;
  template <typename... Args>
  void emplace(Args&&...);
};

struct any {
  // FIXME: CFG based analysis should be able to catch bugs without need of ctor and dtor.
  any();
  ~any();
};

template<typename T>
T any_cast(const any& operand);

template<typename T>
struct reference_wrapper {
  template<typename U>
  reference_wrapper(U &&);
};

template<typename T>
reference_wrapper<T> ref(T& t) noexcept;

template <typename T>
struct [[gsl::Pointer]] iterator {
  T& operator*() const;
};

struct false_type {
    static constexpr bool value = false;
    constexpr operator bool() const noexcept { return value; }
};
struct true_type {
    static constexpr bool value = true;
    constexpr operator bool() const noexcept { return value; }
};

template<class T> struct is_pointer : false_type {};
template<class T> struct is_pointer<T*> : true_type {};
template<class T> struct is_pointer<T* const> : true_type {};

template<class> class function;
template<class R, class... Args>
class function<R(Args...)> {
public:
  template<class F> function(F) {}
  function(const function&) {}
  function(function&&) {}
  template<class F> function& operator=(F) { return *this; }
  function& operator=(const function&) { return *this; }
  function& operator=(function&&) { return *this; }
  ~function();
};

}

void *operator new(std::size_t, void *) noexcept;
void *operator new[](std::size_t, void *) noexcept;
void *operator new(std::size_t, const std::nothrow_t &) noexcept;
void *operator new(std::size_t, std::align_val_t,
                   const std::nothrow_t &) noexcept;

extern "C" void *malloc(std::size_t);
extern "C" void free(void *);
extern "C" void *calloc(std::size_t, std::size_t);
extern "C" void *realloc(void *, std::size_t);

// Marks a use for -Wlifetime-safety. `(void)v` is not one: a discarded-value
// expression performs no lvalue-to-rvalue conversion in C++.
template <typename... Ts> void use(const Ts &...vs);

