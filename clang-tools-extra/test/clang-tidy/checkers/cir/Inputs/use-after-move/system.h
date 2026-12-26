// Uses the declarations of the file that includes it.

#define SYSTEM_COPY(name, x) Item name(x)

inline void system_function() {
  Item s;
  Item moved(static_cast<Item &&>(s));
  Item copied(s);
}
