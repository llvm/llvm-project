// RUN: rm -rf %t && mkdir -p %t
// RUN: clang-doc --format=html --output=%t --executor=standalone %S/../Inputs/conversion_function.cpp
// RUN: FileCheck %s < %t/html/GlobalNamespace/_ZTV8MyStruct.html --check-prefix=CHECK-HTML

// Output correct conversion names.

// CHECK-HTML: <dl id="{{([0-9A-F]{40})}}" class="cpp function">
// CHECK-HTML:     <div><code class="language-cpp code-clang-doc">T <strong>operator T</strong> ()</code></div>
// CHECK-HTML: </dl>
