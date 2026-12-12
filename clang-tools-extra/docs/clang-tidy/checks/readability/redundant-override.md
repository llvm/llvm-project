```{title} clang-tidy - readability-redundant-override
```

# readability-redundant-override

Finds virtual overrides that only forward their arguments to the inherited
implementation on the same object, without changing its interface.

For example:

```c++
struct Base {
  virtual void f() {}
};

struct Derived : Base {
  void f() override { Base::f(); }
};
```

becomes:

```c++
struct Base {
  virtual void f() {}
};

struct Derived : Base {};
```
