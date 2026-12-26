#include <cstddef>
#include <type_traits>
#include <utility>

// REVISION == 0: legacy linear `__head`/`__tail` union for all sizes.
// REVISION == 1: 8-ary tree union (`__c0_`..`__c7_`) for > 8 alternatives,
//                linear `__head`/`__tail` leaves for <= 8 alternatives.

namespace std {
namespace __lldb {

template <std::size_t _Ip> struct in_place_index_t {
  explicit in_place_index_t() = default;
};
template <std::size_t _Ip>
inline constexpr in_place_index_t<_Ip> in_place_index{};

struct __valueless_t {};
enum class _Trait { _TriviallyAvailable, _Available, _Unavailable };

template <std::size_t _Index, class _Tp> struct __alt {
  template <class... _Args>
  explicit constexpr __alt(_Args &&...__args)
      : __value(std::forward<_Args>(__args)...) {}
  _Tp __value;
};

template <_Trait _DestructibleTrait, std::size_t _Index, class... _Types>
union __union;

template <_Trait _DestructibleTrait, std::size_t _Index>
union __union<_DestructibleTrait, _Index> {};

template <_Trait _DestructibleTrait, std::size_t _Index, class _Tp,
          class... _Types>
union __union<_DestructibleTrait, _Index, _Tp, _Types...> {
  explicit constexpr __union(__valueless_t) : __dummy{} {}

  template <class... _Args>
  explicit constexpr __union(in_place_index_t<0>, _Args &&...__args)
      : __head(std::forward<_Args>(__args)...) {}

  template <std::size_t _Ip, class... _Args>
  explicit constexpr __union(in_place_index_t<_Ip>, _Args &&...__args)
      : __tail(in_place_index<_Ip - 1>, std::forward<_Args>(__args)...) {}

  char __dummy;
  __alt<_Index, _Tp> __head;
  __union<_DestructibleTrait, _Index + 1, _Types...> __tail;
};

#if REVISION == 1
template <std::size_t _Ip, class _Tp, class... _Types> struct __type_at {
  using type = typename __type_at<_Ip - 1, _Types...>::type;
};
template <class _Tp, class... _Types> struct __type_at<0, _Tp, _Types...> {
  using type = _Tp;
};

template <class _Seq> struct __union_slice;
template <std::size_t... _Is>
struct __union_slice<std::index_sequence<_Is...>> {
  template <_Trait _DestructibleTrait, std::size_t _Index, std::size_t _Offset,
            class... _Types>
  using _Apply = __union<_DestructibleTrait, _Index,
                         typename __type_at<_Offset + _Is, _Types...>::type...>;
};

template <_Trait _DestructibleTrait, std::size_t _Index, class _Tp0, class _Tp1,
          class _Tp2, class _Tp3, class _Tp4, class _Tp5, class _Tp6,
          class _Tp7, class _Tp8, class... _Rest>
union __union<_DestructibleTrait, _Index, _Tp0, _Tp1, _Tp2, _Tp3, _Tp4, _Tp5,
              _Tp6, _Tp7, _Tp8, _Rest...> {
  static constexpr std::size_t __size_ = 9 + sizeof...(_Rest);
  static constexpr std::size_t __b1_ = __size_ / 8;
  static constexpr std::size_t __b2_ = (__size_ * 2) / 8;
  static constexpr std::size_t __b3_ = (__size_ * 3) / 8;
  static constexpr std::size_t __b4_ = (__size_ * 4) / 8;
  static constexpr std::size_t __b5_ = (__size_ * 5) / 8;
  static constexpr std::size_t __b6_ = (__size_ * 6) / 8;
  static constexpr std::size_t __b7_ = (__size_ * 7) / 8;

  template <std::size_t _First, std::size_t _Last>
  using __child =
      typename __union_slice<std::make_index_sequence<_Last - _First>>::
          template _Apply<_DestructibleTrait, _Index + _First, _First, _Tp0,
                          _Tp1, _Tp2, _Tp3, _Tp4, _Tp5, _Tp6, _Tp7, _Tp8,
                          _Rest...>;

  explicit constexpr __union(__valueless_t) : __dummy_{} {}

  template <std::size_t _Ip, class... _Args,
            std::enable_if_t<(_Ip < __b1_), int> = 0>
  explicit constexpr __union(in_place_index_t<_Ip>, _Args &&...__args)
      : __c0_(in_place_index<_Ip>, std::forward<_Args>(__args)...) {}
  template <std::size_t _Ip, class... _Args,
            std::enable_if_t<(_Ip >= __b1_ && _Ip < __b2_), int> = 0>
  explicit constexpr __union(in_place_index_t<_Ip>, _Args &&...__args)
      : __c1_(in_place_index<_Ip - __b1_>, std::forward<_Args>(__args)...) {}
  template <std::size_t _Ip, class... _Args,
            std::enable_if_t<(_Ip >= __b2_ && _Ip < __b3_), int> = 0>
  explicit constexpr __union(in_place_index_t<_Ip>, _Args &&...__args)
      : __c2_(in_place_index<_Ip - __b2_>, std::forward<_Args>(__args)...) {}
  template <std::size_t _Ip, class... _Args,
            std::enable_if_t<(_Ip >= __b3_ && _Ip < __b4_), int> = 0>
  explicit constexpr __union(in_place_index_t<_Ip>, _Args &&...__args)
      : __c3_(in_place_index<_Ip - __b3_>, std::forward<_Args>(__args)...) {}
  template <std::size_t _Ip, class... _Args,
            std::enable_if_t<(_Ip >= __b4_ && _Ip < __b5_), int> = 0>
  explicit constexpr __union(in_place_index_t<_Ip>, _Args &&...__args)
      : __c4_(in_place_index<_Ip - __b4_>, std::forward<_Args>(__args)...) {}
  template <std::size_t _Ip, class... _Args,
            std::enable_if_t<(_Ip >= __b5_ && _Ip < __b6_), int> = 0>
  explicit constexpr __union(in_place_index_t<_Ip>, _Args &&...__args)
      : __c5_(in_place_index<_Ip - __b5_>, std::forward<_Args>(__args)...) {}
  template <std::size_t _Ip, class... _Args,
            std::enable_if_t<(_Ip >= __b6_ && _Ip < __b7_), int> = 0>
  explicit constexpr __union(in_place_index_t<_Ip>, _Args &&...__args)
      : __c6_(in_place_index<_Ip - __b6_>, std::forward<_Args>(__args)...) {}
  template <std::size_t _Ip, class... _Args,
            std::enable_if_t<(_Ip >= __b7_), int> = 0>
  explicit constexpr __union(in_place_index_t<_Ip>, _Args &&...__args)
      : __c7_(in_place_index<_Ip - __b7_>, std::forward<_Args>(__args)...) {}

  char __dummy_;
  __child<0, __b1_> __c0_;
  __child<__b1_, __b2_> __c1_;
  __child<__b2_, __b3_> __c2_;
  __child<__b3_, __b4_> __c3_;
  __child<__b4_, __b5_> __c4_;
  __child<__b5_, __b6_> __c5_;
  __child<__b6_, __b7_> __c6_;
  __child<__b7_, __size_> __c7_;
};
#endif

template <class... _Types> struct __impl {
#ifdef SMALL_INDEX
  using __index_t = unsigned char;
#else
  using __index_t = unsigned int;
#endif
  __union<_Trait::_TriviallyAvailable, 0, _Types...> __data;
  __index_t __index;

  explicit __impl(__valueless_t tag)
      : __data(tag), __index(static_cast<__index_t>(-1)) {}

  template <std::size_t _Ip, class... _Args>
  explicit __impl(in_place_index_t<_Ip> tag, _Args &&...__args)
      : __data(tag, std::forward<_Args>(__args)...),
        __index(static_cast<__index_t>(_Ip)) {}
};

template <class... _Types> struct variant {
  __impl<_Types...> __impl_;

  explicit variant(__valueless_t tag) : __impl_(tag) {}

  template <std::size_t _Ip, class... _Args>
  explicit variant(in_place_index_t<_Ip> tag, _Args &&...__args)
      : __impl_(tag, std::forward<_Args>(__args)...) {}
};

} // namespace __lldb
} // namespace std

template <int I> struct Tag {
  int x;
};

// Mixed access control makes NonStdLayout (and any enclosing __union)
// non-standard-layout, so constructor-homed debug info emits unconstructed
// sibling child unions as forward declarations (DW_AT_declaration).
template <int I> struct NonStdLayout {
public:
  int a;

private:
  int b;

public:
  explicit NonStdLayout(int x) : a(x), b(x + 1) {}
  int get_b() const { return b; }
};

template <template <int> class Elem, class Seq> struct MakeVariant;
template <template <int> class Elem, std::size_t... Is>
struct MakeVariant<Elem, std::index_sequence<Is...>> {
  using type = std::__lldb::variant<Elem<static_cast<int>(Is)>...>;
};

int main() {
  using std::__lldb::in_place_index;
  using V3 = std::__lldb::variant<int, double, char>;
  using V8 = std::__lldb::variant<int, int, int, int, int, int, int, char>;
  using V9 =
      std::__lldb::variant<int, double, int, int, int, int, int, char, short>;
  using V70 = MakeVariant<Tag, std::make_index_sequence<70>>::type;
  using V9NSL = MakeVariant<NonStdLayout, std::make_index_sequence<9>>::type;
  using V70NSL = MakeVariant<NonStdLayout, std::make_index_sequence<70>>::type;

  V3 v3(in_place_index<2>, 'Z');
  V8 v8(in_place_index<7>, 'Q');
  V9 v9_0(in_place_index<0>, 10);
  V9 v9_1(in_place_index<1>, 2.5);
  V9 v9_7(in_place_index<7>, 'K');
  V9 v9_8(in_place_index<8>, static_cast<short>(42));
  V9 v9_valueless(std::__lldb::__valueless_t{});
  V9 v9_oob(in_place_index<0>, 0);
  v9_oob.__impl_.__index = 99;

  V70 v70_0(in_place_index<0>, Tag<0>{100});
  V70 v70_8(in_place_index<8>, Tag<8>{108});
  V70 v70_9(in_place_index<9>, Tag<9>{109});
  V70 v70_35(in_place_index<35>, Tag<35>{135});
  V70 v70_69(in_place_index<69>, Tag<69>{169});

  // Only construct the last alternative so earlier sibling child unions stay
  // unconstructed (and potentially forward-declared in debug info).
  V9NSL v9_nsl_8(in_place_index<8>, 208);
  V70NSL v70_nsl_69(in_place_index<69>, 269);

  return 0; // Break here
}
