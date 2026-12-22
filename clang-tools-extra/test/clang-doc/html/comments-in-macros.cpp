// RUN: rm -rf %t && mkdir -p %t
// RUN: clang-doc --format=html --doxygen --output=%t --executor=standalone %S/../Inputs/comments-in-macros.cpp
// RUN: FileCheck %s < %t/html/GlobalNamespace/_ZTV7MyClass.html --check-prefix=HTML-MYCLASS-LINE
// RUN: FileCheck %s < %t/html/GlobalNamespace/_ZTV7MyClass.html --check-prefix=HTML-MYCLASS

// HTML-MYCLASS: <div><code class="language-cpp code-clang-doc">int <strong>Add</strong> (int a, int b)</code></div>
// HTML-MYCLASS: <dd class="sig-description">
// HTML-MYCLASS:     <div class="nested-delimiter-container">
// HTML-MYCLASS:         <p>Declare a method to calculate the sum of two numbers</p>
// HTML-MYCLASS:     </div>

// HTML-MYCLASS-LINE: <p class="sig-location">Defined at line 7 of file <code>{{.*}}comments-in-macros.cpp</code></p>
