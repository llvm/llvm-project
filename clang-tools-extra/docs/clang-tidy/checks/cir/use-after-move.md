```{title} clang-tidy - cir-use-after-move
```

# cir-use-after-move

Warns when an object is copied after it was moved from. Enable the check with
`--experimental-cir-checks`. This option exists only in builds with ClangIR
support.

The check analyzes the ClangIR (CIR) of the translation unit, in which it
identifies an object by its storage rather than by the expression that names
it. A move through a reference is therefore matched with a copy that names the
object directly, and the other way around, which
{doc}`bugprone-use-after-move <../bugprone/use-after-move>` doesn't do:

```c++
struct Packet {
  std::string payload, backup;
};

void archive(Packet p) {
  std::string &body = p.payload;
  std::string saved(std::move(body));
  std::string copy(p.payload); // warning: copy of a moved-from object
}
```

The check reports a call of a copy constructor that copies an object after a
call of a move constructor moved from it, when:

- the object is a local variable of class type, including a parameter passed
  by value, or one of its direct data members, possibly named through a local
  reference;
- the object is moved-from on every path to the copy, so a move on one
  branch of an `if` is not enough. A move in a loop also reaches the copies
  in the later iterations of the loop, even if its bounds only allow one, but
  not the code after a `for` or `while` loop, whose body may not run;
- the move and the copy are in separate statements, declarators or
  constructor initializers, which C++ evaluates one after the other;
- nothing in between may have changed the object: an assignment to it, its
  destruction, or any use of it that the analysis doesn't model, such as
  passing it to a function.

```c++
void log(std::string message);
void send(std::string message);

void retry(std::string request) {
  while (!done()) {
    log(request); // warning: copy of a moved-from object
    send(std::move(request)); // note: object moved from here in an earlier
                              // iteration of the loop
  }
}
```

The check has these limitations:

- Each evaluation of a condition is treated as independent, even when its
  result cannot change between loop iterations.
- Only the first copy after a move is reported, and only by a call: a trivial
  copy constructor, which a class with a user-defined move constructor can
  have, is not.
- A copy is only matched with a move of the same object, not of the variable
  that contains it or of one of its members.
- Members of unions, members whose type is an empty class, base class
  subobjects and members of members are not tracked. Accessing bit-fields or
  nested members can stop tracking the containing object.
- The check doesn't follow `switch` statements or exception handlers, and
  stops tracking the objects that they use. This includes the `switch`
  statements in GoogleTest's `EXPECT_*` and `ASSERT_*` macros.
- It doesn't analyze functions with labels, which a `goto` can reach from
  anywhere.
- Like code generation, the check only sees the functions that the
  translation unit emits, so it doesn't analyze an inline function that the
  translation unit doesn't use.

The check analyzes C++ code. ClangIR is incomplete. Most unsupported code,
including code for targets with the Microsoft C++ ABI, produces a remark such
as `CIR analysis incomplete: <reason>`. Some unsupported constructs can
still make clang-tidy crash.
