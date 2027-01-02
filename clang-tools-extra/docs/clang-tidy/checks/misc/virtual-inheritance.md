```{title} clang-tidy - misc-virtual-inheritance
```

# misc-virtual-inheritance

Warns if a class is defined with direct virtual inheritance.

Virtual inheritance avoids duplicate bases in diamond-shaped hierarchies, but has its pitfalls:

- Only the most derived class initializes a virtual base, initializers in intermediate classes are silently ignored.
- Implicit assignment operators may assign a virtual base more than once.
- Virtual bases usually make objects larger and access to them slower.

Only classes that directly specify a virtual base are diagnosed.
Classes that have a virtual base only through one of their other bases are allowed.

For example:

```cpp
class A {};

// Warning: 'A' is a direct virtual base of 'B'.
class B : public virtual A {};

// No warning: 'C' has the virtual base 'A' only through 'B'.
class C : public B {};

// Warning: 'A' is also a direct virtual base of 'D'.
class D : public B, public virtual A {};
```
