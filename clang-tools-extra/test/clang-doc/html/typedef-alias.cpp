// RUN: rm -rf %t && mkdir -p %t
// RUN: clang-doc --format=html --output=%t --executor=standalone %S/../Inputs/typedef-alias.cpp
// RUN: FileCheck %s < %t/html/GlobalNamespace/index.html -check-prefix=HTML-GLOBAL
// RUN: FileCheck %s < %t/html/GlobalNamespace/_ZTV6Vector.html -check-prefix=HTML-VECTOR

// HTML-GLOBAL:      <summary class="sidebar-section">Typedefs</summary>
// HTML-GLOBAL-NEXT: <ul>
// HTML-GLOBAL-NEXT:     <li class="sidebar-item-container">
// HTML-GLOBAL-NEXT:         <a class="sidebar-item" href="#{{([0-9A-F]{40})}}">u_long</a>
// HTML-GLOBAL-NEXT:     </li>
// HTML-GLOBAL-NEXT:     <li class="sidebar-item-container">
// HTML-GLOBAL-NEXT:         <a class="sidebar-item" href="#{{([0-9A-F]{40})}}">IntPtr</a>
// HTML-GLOBAL-NEXT:     </li>
// HTML-GLOBAL-NEXT:     <li class="sidebar-item-container">
// HTML-GLOBAL-NEXT:         <a class="sidebar-item" href="#{{([0-9A-F]{40})}}">Vec</a>
// HTML-GLOBAL-NEXT:     </li>
// HTML-GLOBAL-NEXT:     <li class="sidebar-item-container">
// HTML-GLOBAL-NEXT:         <a class="sidebar-item" href="#{{([0-9A-F]{40})}}">IntVec</a>
// HTML-GLOBAL-NEXT:     </li>
// HTML-GLOBAL-NEXT: </ul>
// HTML-GLOBAL:      <section id="Typedefs" class="section-container">
// HTML-GLOBAL-NEXT:     <h2>Typedefs</h2>
// HTML-GLOBAL-NEXT:     <dl id="{{([0-9A-F]{40})}}" class="cpp type">
// HTML-GLOBAL:              <div><code class="language-cpp code-clang-doc">using <strong>u_long</strong> = unsigned long</code></div>
// HTML-GLOBAL:              <div class="nested-delimiter-container">
// HTML-GLOBAL-NEXT:             <p>This is u_long</p>
// HTML-GLOBAL-NEXT:         </div>
// HTML-GLOBAL-NEXT:         <p class="sig-location">Defined at line 2 of file <code>{{.*}}typedef-alias.cpp</code></p>
// HTML-GLOBAL:          <dl id="{{([0-9A-F]{40})}}" class="cpp type">
// HTML-GLOBAL:              <div><code class="language-cpp code-clang-doc">typedef <strong>IntPtr</strong> int *</code></div>
// HTML-GLOBAL:              <div class="nested-delimiter-container">
// HTML-GLOBAL-NEXT:             <p>This is IntPtr</p>
// HTML-GLOBAL-NEXT:         </div>
// HTML-GLOBAL-NEXT:         <p class="sig-location">Defined at line 5 of file <code>{{.*}}typedef-alias.cpp</code></p>
// HTML-GLOBAL:          <dl id="{{([0-9A-F]{40})}}" class="cpp type">
// HTML-GLOBAL:              <div><code class="language-cpp code-clang-doc">template &lt;typename T&gt;</code></div>
// HTML-GLOBAL-NEXT:         <div><code class="language-cpp code-clang-doc">using <strong>Vec</strong> = Vector&lt;T&gt;</code></div>
// HTML-GLOBAL:              <p class="sig-location">Defined at line 12 of file <code>{{.*}}typedef-alias.cpp</code></p>
// HTML-GLOBAL:          <dl id="{{([0-9A-F]{40})}}" class="cpp type">
// HTML-GLOBAL:              <div><code class="language-cpp code-clang-doc">using <strong>IntVec</strong> = Vector&lt;int&gt;</code></div>
// HTML-GLOBAL:              <p class="sig-location">Defined at line 14 of file <code>{{.*}}typedef-alias.cpp</code></p>
// HTML-GLOBAL:      </section>

// HTML-VECTOR:      <summary class="sidebar-section">Typedefs</summary>
// HTML-VECTOR-NEXT: <ul>
// HTML-VECTOR-NEXT:     <li class="sidebar-item-container">
// HTML-VECTOR-NEXT:         <a class="sidebar-item" href="#{{([0-9A-F]{40})}}">Ptr</a>
// HTML-VECTOR-NEXT:     </li>
// HTML-VECTOR-NEXT: </ul>
// HTML-VECTOR:      <section id="Typedefs" class="section-container">
// HTML-VECTOR-NEXT:     <h2>Typedefs</h2>
// HTML-VECTOR-NEXT:     <dl id="{{([0-9A-F]{40})}}" class="cpp type">
// HTML-VECTOR:              <div><code class="language-cpp code-clang-doc">using <strong>Ptr</strong> = IntPtr</code></div>
// HTML-VECTOR:              <div class="nested-delimiter-container">
// HTML-VECTOR-NEXT:             <p>This is a Ptr</p>
// HTML-VECTOR-NEXT:         </div>
// HTML-VECTOR-NEXT:         <p class="sig-location">Defined at line 9 of file <code>{{.*}}typedef-alias.cpp</code></p>
// HTML-VECTOR:      </section>
