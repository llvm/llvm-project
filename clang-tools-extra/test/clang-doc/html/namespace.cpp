// RUN: rm -rf %t && mkdir -p %t
// RUN: clang-doc --format=html --output=%t --executor=standalone %S/../Inputs/namespace-html-md.cpp
// RUN: FileCheck %s < %t/html/GlobalNamespace/index.html -check-prefix=HTML-GLOBAL-INDEX
// RUN: FileCheck %s < %t/html/@nonymous_namespace/_ZTVN12_GLOBAL__N_19AnonClassE.html -check-prefix=HTML-ANON-CLASS-LINE
// RUN: FileCheck %s < %t/html/@nonymous_namespace/_ZTVN12_GLOBAL__N_19AnonClassE.html -check-prefix=HTML-ANON-CLASS
// RUN: FileCheck %s < %t/html/@nonymous_namespace/index.html -check-prefix=HTML-ANON-INDEX-LINE
// RUN: FileCheck %s < %t/html/@nonymous_namespace/index.html -check-prefix=HTML-ANON-INDEX
// RUN: FileCheck %s < %t/html/AnotherNamespace/_ZTVN16AnotherNamespace23ClassInAnotherNamespaceE.html -check-prefix=HTML-ANOTHER-CLASS-LINE
// RUN: FileCheck %s < %t/html/AnotherNamespace/_ZTVN16AnotherNamespace23ClassInAnotherNamespaceE.html -check-prefix=HTML-ANOTHER-CLASS
// RUN: FileCheck %s < %t/html/AnotherNamespace/index.html -check-prefix=HTML-ANOTHER-INDEX-LINE
// RUN: FileCheck %s < %t/html/AnotherNamespace/index.html -check-prefix=HTML-ANOTHER-INDEX
// RUN: FileCheck %s < %t/html/PrimaryNamespace/NestedNamespace/_ZTVN16PrimaryNamespace15NestedNamespace22ClassInNestedNamespaceE.html -check-prefix=HTML-NESTED-CLASS-LINE
// RUN: FileCheck %s < %t/html/PrimaryNamespace/NestedNamespace/_ZTVN16PrimaryNamespace15NestedNamespace22ClassInNestedNamespaceE.html -check-prefix=HTML-NESTED-CLASS
// RUN: FileCheck %s < %t/html/PrimaryNamespace/NestedNamespace/index.html -check-prefix=HTML-NESTED-INDEX-LINE
// RUN: FileCheck %s < %t/html/PrimaryNamespace/NestedNamespace/index.html -check-prefix=HTML-NESTED-INDEX
// RUN: FileCheck %s < %t/html/PrimaryNamespace/index.html -check-prefix=HTML-PRIMARY-INDEX-LINE
// RUN: FileCheck %s < %t/html/PrimaryNamespace/index.html -check-prefix=HTML-PRIMARY-INDEX
// RUN: FileCheck %s < %t/html/PrimaryNamespace/_ZTVN16PrimaryNamespace23ClassInPrimaryNamespaceE.html -check-prefix=HTML-PRIMARY-CLASS-LINE
// RUN: FileCheck %s < %t/html/PrimaryNamespace/_ZTVN16PrimaryNamespace23ClassInPrimaryNamespaceE.html -check-prefix=HTML-PRIMARY-CLASS

// HTML-ANON-INDEX-LINE: <p class="sig-location">Defined at line 3 of file <code>{{.*}}namespace-html-md.cpp</code></p>
// HTML-ANON-CLASS-LINE: <p class="sig-location">Defined at line 4 of file <code>{{.*}}namespace-html-md.cpp</code></p>
// HTML-ANON-CLASS: <h1 class="hero__title-large">class AnonClass</h1>

// HTML-ANON-INDEX: <nav class="breadcrumb-nav" aria-label="Breadcrumb">
// HTML-ANON-INDEX:     <a href="../GlobalNamespace/index.html" class="breadcrumb-item">Global Namespace</a>
// HTML-ANON-INDEX: </nav>
// HTML-ANON-INDEX: <h1 class="hero__title-large">@nonymous_namespace</h1>
// HTML-ANON-INDEX:     <h2>Records</h2>
// HTML-ANON-INDEX:         <ul class="class-container">
// HTML-ANON-INDEX:             <li id="{{([0-9A-F]{40})}}">
// HTML-ANON-INDEX:                 <a href="_ZTVN12_GLOBAL__N_19AnonClassE.html">
// HTML-ANON-INDEX:                     <pre><code class="language-cpp code-clang-doc">class AnonClass</code></pre>
// HTML-ANON-INDEX:                 </a>
// HTML-ANON-INDEX:             </li>
// HTML-ANON-INDEX-NOT: <h2 id="Functions">Functions</h2>
// HTML-ANON-INDEX-NOT: <h3 id="{{([0-9A-F]{40})}}">anonFunction</h3>
// HTML-ANON-INDEX-NOT: <p>void anonFunction()</p>

// HTML-PRIMARY-INDEX-LINE: <p class="sig-location">Defined at line 10 of file <code>{{.*}}namespace-html-md.cpp</code></p>
// HTML-PRIMARY-CLASS-LINE: <p class="sig-location">Defined at line 12 of file <code>{{.*}}namespace-html-md.cpp</code></p>

// HTML-PRIMARY-CLASS: <nav class="breadcrumb-nav" aria-label="Breadcrumb">
// HTML-PRIMARY-CLASS:     <a href="../GlobalNamespace/index.html" class="breadcrumb-item">Global Namespace</a> <span class="breadcrumb-sep" aria-hidden="true">/</span>
// HTML-PRIMARY-CLASS:     <a href="./index.html" class="breadcrumb-item">PrimaryNamespace</a>
// HTML-PRIMARY-CLASS: </nav>
// HTML-PRIMARY-CLASS: <h1 class="hero__title-large">class ClassInPrimaryNamespace</h1>

// HTML-NESTED-INDEX-LINE: <p class="sig-location">Defined at line 17 of file <code>{{.*}}namespace-html-md.cpp</code></p>
// HTML-NESTED-CLASS-LINE: <p class="sig-location">Defined at line 19 of file <code>{{.*}}namespace-html-md.cpp</code></p>

// HTML-NESTED-CLASS: <nav class="breadcrumb-nav" aria-label="Breadcrumb">
// HTML-NESTED-CLASS:     <a href="../../GlobalNamespace/index.html" class="breadcrumb-item">Global Namespace</a> <span class="breadcrumb-sep" aria-hidden="true">/</span>
// HTML-NESTED-CLASS:     <a href="../index.html" class="breadcrumb-item">PrimaryNamespace</a> <span class="breadcrumb-sep" aria-hidden="true">/</span>
// HTML-NESTED-CLASS:     <a href="./index.html" class="breadcrumb-item">NestedNamespace</a>
// HTML-NESTED-CLASS: </nav>
// HTML-NESTED-CLASS: <h1 class="hero__title-large">class ClassInNestedNamespace</h1>

// HTML-NESTED-INDEX: <nav class="breadcrumb-nav" aria-label="Breadcrumb">
// HTML-NESTED-INDEX:     <a href="../../GlobalNamespace/index.html" class="breadcrumb-item">Global Namespace</a> <span class="breadcrumb-sep" aria-hidden="true">/</span>
// HTML-NESTED-INDEX:     <a href="../index.html" class="breadcrumb-item">PrimaryNamespace</a>
// HTML-NESTED-INDEX: </nav>
// HTML-NESTED-INDEX: <h1 class="hero__title-large">NestedNamespace</h1>
// HTML-NESTED-INDEX:     <h2>Records</h2>
// HTML-NESTED-INDEX:     <ul class="class-container">
// HTML-NESTED-INDEX:         <li id="{{([0-9A-F]{40})}}">
// HTML-NESTED-INDEX:             <a href="_ZTVN16PrimaryNamespace15NestedNamespace22ClassInNestedNamespaceE.html">
// HTML-NESTED-INDEX:                 <pre><code class="language-cpp code-clang-doc">class ClassInNestedNamespace</code></pre>
// HTML-NESTED-INDEX:             </a>
// HTML-NESTED-INDEX:         </li>
// HTML-NESTED-INDEX:     </ul>
// HTML-NESTED-INDEX:         <div><code class="language-cpp code-clang-doc">void <strong>functionInNestedNamespace</strong> ()</code></div>
// HTML-NESTED-INDEX:         <dd class="sig-description">
// HTML-NESTED-INDEX:             <div class="nested-delimiter-container">
// HTML-NESTED-INDEX:                 <p>Function in NestedNamespace</p>
// HTML-NESTED-INDEX:             </div>
// HTML-NESTED-INDEX:         <p class="sig-location">Defined at line 17 of file <code>{{.*}}namespace-html-md.cpp</code></p>
// HTML-NESTED-INDEX:     </dd>

// HTML-PRIMARY-INDEX: <nav class="breadcrumb-nav" aria-label="Breadcrumb">
// HTML-PRIMARY-INDEX:     <a href="../GlobalNamespace/index.html" class="breadcrumb-item">Global Namespace</a>
// HTML-PRIMARY-INDEX: </nav>
// HTML-PRIMARY-INDEX: <h1 class="hero__title-large">PrimaryNamespace</h1>
// HTML-PRIMARY-INDEX-NOT: <h2 id="Namespaces">Namespaces</h2>
// HTML-PRIMARY-INDEX-NOT: <a href="NestedNamespace{{[\/]}}index.html">NestedNamespace</a>
// HTML-PRIMARY-INDEX:      <h2>Records</h2>
// HTML-PRIMARY-INDEX:          <ul class="class-container">
// HTML-PRIMARY-INDEX:              <li id="{{([0-9A-F]{40})}}">
// HTML-PRIMARY-INDEX:                  <a href="_ZTVN16PrimaryNamespace23ClassInPrimaryNamespaceE.html">
// HTML-PRIMARY-INDEX:                      <pre><code class="language-cpp code-clang-doc">class ClassInPrimaryNamespace</code></pre>
// HTML-PRIMARY-INDEX:                 </a>
// HTML-PRIMARY-INDEX:              </li>
// HTML-PRIMARY-INDEX:          </ul>
// HTML-PRIMARY-INDEX:          <div><code class="language-cpp code-clang-doc">void <strong>functionInPrimaryNamespace</strong> ()</code></div>
// HTML-PRIMARY-INDEX:          <dd class="sig-description">
// HTML-PRIMARY-INDEX:              <div class="nested-delimiter-container">
// HTML-PRIMARY-INDEX:                  <p>Function in PrimaryNamespace</p>
// HTML-PRIMARY-INDEX:              </div>
// HTML-PRIMARY-INDEX:          <p class="sig-location">Defined at line 10 of file <code>{{.*}}namespace-html-md.cpp</code></p>
// HTML-PRIMARY-INDEX:      </dd>
// HTML-PRIMARY-INDEX      <h2>Inner Classes</h2>
// HTML-PRIMARY-INDEX          <ul class="class-container">
// HTML-PRIMARY-INDEX              <li id="{{([0-9A-F]{40})}}">
// HTML-PRIMARY-INDEX                  <a href="_ZTVN16PrimaryNamespace23ClassInPrimaryNamespaceE.html">
// HTML-PRIMARY-INDEX                      <pre><code class="language-cpp code-clang-doc">class ClassInPrimaryNamespace</code></pre>
// HTML-PRIMARY-INDEX                  </a>
// HTML-PRIMARY-INDEX              </li>
// HTML-PRIMARY-INDEX          </ul>

// HTML-ANOTHER-INDEX-LINE: <p class="sig-location">Defined at line 26 of file <code>{{.*}}namespace-html-md.cpp</code></p>
// HTML-ANOTHER-CLASS-LINE: <p class="sig-location">Defined at line 28 of file <code>{{.*}}namespace-html-md.cpp</code></p>

// HTML-ANOTHER-CLASS: <nav class="breadcrumb-nav" aria-label="Breadcrumb">
// HTML-ANOTHER-CLASS:     <a href="../GlobalNamespace/index.html" class="breadcrumb-item">Global Namespace</a> <span class="breadcrumb-sep" aria-hidden="true">/</span>
// HTML-ANOTHER-CLASS:     <a href="./index.html" class="breadcrumb-item">AnotherNamespace</a>
// HTML-ANOTHER-CLASS: </nav>
// HTML-ANOTHER-CLASS: <h1 class="hero__title-large">class ClassInAnotherNamespace</h1>

// HTML-ANOTHER-INDEX: <nav class="breadcrumb-nav" aria-label="Breadcrumb">
// HTML-ANOTHER-INDEX:     <a href="../GlobalNamespace/index.html" class="breadcrumb-item">Global Namespace</a>
// HTML-ANOTHER-INDEX: </nav>
// HTML-ANOTHER-INDEX: <h1 class="hero__title-large">AnotherNamespace</h1>
// HTML-ANOTHER-INDEX:     <h2>Records</h2>
// HTML-ANOTHER-INDEX:     <ul class="class-container">
// HTML-ANOTHER-INDEX:         <li id="{{([0-9A-F]{40})}}">
// HTML-ANOTHER-INDEX:             <a href="_ZTVN16AnotherNamespace23ClassInAnotherNamespaceE.html">
// HTML-ANOTHER-INDEX:                 <pre><code class="language-cpp code-clang-doc">class ClassInAnotherNamespace</code></pre>
// HTML-ANOTHER-INDEX:             </a>
// HTML-ANOTHER-INDEX:         </li>
// HTML-ANOTHER-INDEX:     </ul>
// HTML-ANOTHER-INDEX:         <div><code class="language-cpp code-clang-doc">void <strong>functionInAnotherNamespace</strong> ()</code></div>
// HTML-ANOTHER-INDEX:         <dd class="sig-description">
// HTML-ANOTHER-INDEX:             <div class="nested-delimiter-container">
// HTML-ANOTHER-INDEX:                 <p>Function in AnotherNamespace</p>
// HTML-ANOTHER-INDEX:             </div>
// HTML-ANOTHER-INDEX:         <p class="sig-location">Defined at line 26 of file <code>{{.*}}namespace-html-md.cpp</code></p>
// HTML-ANOTHER-INDEX:     </dd>
// HTML-ANOTHER-INDEX: </dl>

// HTML-GLOBAL-INDEX-NOT: <div id="main-content" class="col-xs-12 col-sm-9 col-md-8 main-content">
// HTML-GLOBAL-INDEX-NOT: <h1>Global Namespace</h1>
// HTML-GLOBAL-INDEX-NOT: <h2 id="Namespaces">Namespaces</h2>
// HTML-GLOBAL-INDEX-NOT: <li>@nonymous_namespace</li>
// HTML-GLOBAL-INDEX-NOT: <li>AnotherNamespace</li>
// HTML-GLOBAL-INDEX-NOT: <li>PrimaryNamespace</li>
