// RUN: rm -rf %t && mkdir -p %t
// RUN: clang-doc --format=html --doxygen --output=%t --executor=standalone %S/../Inputs/mustache-index.cpp
// RUN: FileCheck %s < %t/html/GlobalNamespace/index.html

// CHECK:       <summary class="sidebar-section">Enums</summary>
// CHECK-NEXT:  <ul>
// CHECK-NEXT:      <li class="sidebar-item-container">
// CHECK-NEXT:          <a class="sidebar-item" href="#{{[0-9A-F]*}}">Color</a>
// CHECK-NEXT:      </li>
// CHECK-NEXT:  </ul>
// CHECK:       <summary class="sidebar-section">Records</summary>
// CHECK-NEXT:  <ul>
// CHECK-NEXT:      <li class="sidebar-item-container">
// CHECK-NEXT:          <a class="sidebar-item" href="#{{[0-9A-F]*}}">Foo</a>
// CHECK-NEXT:      </li>
// CHECK-NEXT:  </ul>

// CHECK:       <section id="Enums" class="section-container">
// CHECK-NEXT:      <h2>Enumerations</h2>
// CHECK-NEXT:      <div>
// CHECK-NEXT:          <dl id="{{[0-9A-F]*}}" class="cpp enum">
// CHECK:                   <div class="sig-code"><code class="language-cpp code-clang-doc">enum <strong>Color</strong></code></div>
// CHECK:                   <table class="table-wrapper">
// CHECK-NEXT:                  <thead>
// CHECK-NEXT:                      <tr>
// CHECK-NEXT:                          <th scope="col">Name</th>
// CHECK-NEXT:                          <th scope="col">Value</th>
// CHECK-NEXT:                      </tr>
// CHECK-NEXT:                  </thead>
// CHECK-NEXT:                  <tbody>
// CHECK-NEXT:                      <tr>
// CHECK-NEXT:                          <td><code>RED</code></td>
// CHECK-NEXT:                          <td><code>0</code></td>
// CHECK-NEXT:                      </tr>
// CHECK-NEXT:                      <tr>
// CHECK-NEXT:                          <td><code>BLUE</code></td>
// CHECK-NEXT:                          <td><code>1</code></td>
// CHECK-NEXT:                      </tr>
// CHECK-NEXT:                      <tr>
// CHECK-NEXT:                          <td><code>GREEN</code></td>
// CHECK-NEXT:                          <td><code>2</code></td>
// CHECK-NEXT:                      </tr>
// CHECK-NEXT:                  </tbody>
// CHECK-NEXT:              </table>
// CHECK:                   <p class="sig-location">Defined at line 1 of file <code>{{.*}}mustache-index.cpp</code></p>
// CHECK:               </dl>
// CHECK-NEXT:      </div>
// CHECK-NEXT:  </section>

// CHECK:       <section id="Records" class="section-container">
// CHECK-NEXT:      <h2>Records</h2>
// CHECK-NEXT:      <ul class="class-container">
// CHECK-NEXT:          <li id="{{[0-9A-F]*}}">
// CHECK-NEXT:              <a href="_ZTV3Foo.html">
// CHECK-NEXT:                  <pre><code class="language-cpp code-clang-doc">class Foo</code></pre>
// CHECK-NEXT:              </a>
// CHECK-NEXT:          </li>
// CHECK-NEXT:      </ul>
// CHECK-NEXT:  </section>
