// Free operators that DIL must match by parameter types, not by name alone.
enum Shade { Light, Dark, Big = 40 };
Shade g_s1 = Light, g_s2 = Dark, g_big = Big;
int *g_null = nullptr;

struct Point {
  int x;
  __attribute__((always_inline)) inline int operator+(Shade r) const {
    return x + int(r);
  }
};
struct Box {
  int x;
  int operator+(Shade r) const;
};
__attribute__((noinline)) int Box::operator+(Shade r) const {
  return x + int(r);
}
bool operator==(const Point &l, const Point &r) { return l.x == r.x; }
__attribute__((always_inline)) inline bool operator!=(const Point &l,
                                                      const Point &r) {
  return l.x != r.x;
}
__attribute__((always_inline)) inline int operator^(Shade l, Shade r) {
  return int(l) + int(r) + 1;
}
int operator%(int l, const Shade &r) { return l % (int(r) + 2); }
int operator/(int l, Shade r) { return l / (int(r) + 1); }
int operator<<(int l, Shade r) { return l + int(r); }
int *operator+(int *p, Shade r) { return p; }
Shade operator-(Shade s) { return Shade(1 - int(s)); }

int use_inlined_candidates() {
  Point p1{1}, p2{2};
  Box b{3};
  return (p1 != p2) + (p1 + g_s2) + (b + g_s2) + (g_s1 ^ g_s2);
}
