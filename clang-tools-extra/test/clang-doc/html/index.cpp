// RUN: rm -rf %t && mkdir -p %t
// RUN: clang-doc --format=html --pretty-json --output=%t --executor=standalone %S/../Inputs/index.cpp
// RUN: FileCheck %s < %t/html/index.html -check-prefix=CHECK-HTML

// CHECK-HTML:         <div class="layout">
// CHECK-HTML-NEXT:        <nav id="sidebar" class="sidebar" aria-label="Page navigation">
// CHECK-HTML:                 <div class="sidebar-title"></div>
// CHECK-HTML-NEXT:            <ul>
// CHECK-HTML-NEXT:                <li>
// CHECK-HTML-NEXT:                    <details open>
// CHECK-HTML-NEXT:                        <summary class="sidebar-section">Index</summary>
// CHECK-HTML-NEXT:                        <ul>
// CHECK-HTML-NEXT:                            <li class="sidebar-item-container">
// CHECK-HTML-NEXT:                                <a class="sidebar-item" href="#{{([0-9A-F]{40})}}">GlobalNamespace</a>
// CHECK-HTML-NEXT:                            </li>
// CHECK-HTML-NEXT:                            <li class="sidebar-item-container">
// CHECK-HTML-NEXT:                                <a class="sidebar-item" href="#{{([0-9A-F]{40})}}">inner</a>
// CHECK-HTML-NEXT:                            </li>
// CHECK-HTML-NEXT:                        </ul>
// CHECK-HTML-NEXT:                    </details>
// CHECK-HTML-NEXT:                </li>
// CHECK-HTML-NEXT:            </ul>
// CHECK-HTML-NEXT:        </nav>
// CHECK-HTML-NEXT:        <div class="resizer" id="resizer" aria-hidden="true"></div>
// CHECK-HTML-NEXT:        <main id="main-content" class="content" tabindex="-1">
// CHECK-HTML-NEXT:            <section id="Index" class="section-container">
// CHECK-HTML-NEXT:                <h1 class="hero__title-large"> Index</h1>
// CHECK-HTML-NEXT:                <div>
// CHECK-HTML-NEXT:                    <a href="GlobalNamespace/index.html">
// CHECK-HTML-NEXT:                        <pre><code id="{{([0-9A-F]{40})}}" class="language-cpp code-clang-doc">namespace GlobalNamespace</code></pre>
// CHECK-HTML-NEXT:                    </a>
// CHECK-HTML-NEXT:                </div>
// CHECK-HTML-NEXT:                <div>
// CHECK-HTML-NEXT:                    <a href="inner/index.html">
// CHECK-HTML-NEXT:                        <pre><code id="{{([0-9A-F]{40})}}" class="language-cpp code-clang-doc">namespace inner</code></pre>
// CHECK-HTML-NEXT:                    </a>
// CHECK-HTML-NEXT:                </div>
// CHECK-HTML-NEXT:            </section>
// CHECK-HTML-NEXT:        </main>
