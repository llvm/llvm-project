```{title} clang-tidy - bugprone-unique-ptr-non-virtual-destructor
```

# bugprone-unique-ptr-non-virtual-destructor

Finds `std::unique_ptr<Base>` objects that take ownership of a `Derived`
object where `Base` does not have a virtual destructor.

The default deleter of `std::unique_ptr<Base>` deletes the object through a
pointer to `Base`. If the object is a `Derived` and the destructor of `Base` is
not virtual, the behavior is undefined. In practice, the destructor of
`Derived` is usually not called, which can leak resources.

Example:

```c++
struct Base {};
struct Derived : Base {
  std::string Name;
};

std::unique_ptr<Base> create() {
  return std::make_unique<Derived>();
  // warning: 'Derived' may be deleted through a pointer to 'Base', which has a non-virtual destructor
}

void replace(std::unique_ptr<Base> &Ptr) {
  Ptr.reset(new Derived);
  // warning: 'Derived' may be deleted through a pointer to 'Base', which has a non-virtual destructor
}
```

To fix the warning, make the destructor of the base class virtual, or keep the
object in a `std::unique_ptr<Derived>`.

The check does not warn if the resulting `std::unique_ptr` has a custom
deleter, or if the base class has a destroying `operator delete`.

Conversions that happen inside a system header are not reported, for example
`Pointers.emplace_back(std::make_unique<Derived>())` on a
`std::vector<std::unique_ptr<Base>>`.
