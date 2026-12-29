// RUN: rm -rf %t && mkdir -p %t
// RUN: clang-doc --format=html --doxygen --output=%t --executor=standalone %S/../Inputs/enum.cpp
// RUN: FileCheck %s < %t/html/GlobalNamespace/index.html --check-prefix=HTML-INDEX
// RUN: FileCheck %s < %t/html/GlobalNamespace/_ZTV7Animals.html --check-prefix=HTML-ANIMAL
// RUN: FileCheck %s < %t/html/GlobalNamespace/_ZTV15FilePermissions.html --check-prefix=HTML-PERM
// RUN: FileCheck %s < %t/html/Vehicles/index.html --check-prefix=HTML-VEHICLES

// HTML-INDEX-LABEL: <dl id="{{([0-9A-F]{40})}}" class="cpp enum">
// HTML-INDEX:     <div class="sig-code"><code class="language-cpp code-clang-doc">enum <strong>Color</strong></code></div>
// HTML-INDEX:     <table class="table-wrapper">
// HTML-INDEX-NEXT:         <thead>
// HTML-INDEX-NEXT:             <tr>
// HTML-INDEX-NEXT:                 <th scope="col">Name</th>
// HTML-INDEX-NEXT:                 <th scope="col">Value</th>
// HTML-INDEX-NEXT:                 <th scope="col">Comments</th>
// HTML-INDEX-NEXT:             </tr>
// HTML-INDEX-NEXT:         </thead>
// HTML-INDEX-NEXT:         <tbody>
// HTML-INDEX-NEXT:             <tr>
// HTML-INDEX-NEXT:                 <td><code>Red</code></td>
// HTML-INDEX-NEXT:                 <td><code>0</code></td>
// HTML-INDEX-NEXT:                 <td>
// HTML-INDEX-NEXT:                   <p class="paragraph-container">
// HTML-INDEX-NEXT:                       Comment 1<br>
// HTML-INDEX-NEXT:                   </p>
// HTML-INDEX-NEXT:                 </td>
// HTML-INDEX-NEXT:             </tr>
// HTML-INDEX-NEXT:             <tr>
// HTML-INDEX-NEXT:                 <td><code>Green</code></td>
// HTML-INDEX-NEXT:                 <td><code>1</code></td>
// HTML-INDEX-NEXT:                 <td>
// HTML-INDEX-NEXT:                   <p class="paragraph-container">
// HTML-INDEX-NEXT:                       Comment 2<br>
// HTML-INDEX-NEXT:                   </p>
// HTML-INDEX-NEXT:                 </td>
// HTML-INDEX-NEXT:             </tr>
// HTML-INDEX-NEXT:             <tr>
// HTML-INDEX-NEXT:                 <td><code>Blue</code></td>
// HTML-INDEX-NEXT:                 <td><code>2</code></td>
// HTML-INDEX-NEXT:                 <td>
// HTML-INDEX-NEXT:                   <p class="paragraph-container">
// HTML-INDEX-NEXT:                       Comment 3<br>
// HTML-INDEX-NEXT:                   </p>
// HTML-INDEX-NEXT:                 </td>
// HTML-INDEX-NEXT:             </tr>
// HTML-INDEX-NEXT:         </tbody>
// HTML-INDEX-NEXT:     </table>
// HTML-INDEX:       <div class="nested-delimiter-container">
// HTML-INDEX-NEXT:           <p>For specifying RGB colors</p>
// HTML-INDEX-NEXT:       </div>
// HTML-INDEX:        </dl>

// HTML-INDEX-LABEL: <dl id="{{([0-9A-F]{40})}}" class="cpp enum">
// HTML-INDEX:     <div class="sig-code"><code class="language-cpp code-clang-doc">enum class <strong>Shapes</strong></code></div>
// HTML-INDEX:     <table class="table-wrapper">
// HTML-INDEX-NEXT:         <thead>
// HTML-INDEX-NEXT:             <tr>
// HTML-INDEX-NEXT:                 <th scope="col">Name</th>
// HTML-INDEX-NEXT:                 <th scope="col">Value</th>
// HTML-INDEX-NEXT:                 <th scope="col">Comments</th>
// HTML-INDEX-NEXT:             </tr>
// HTML-INDEX-NEXT:         </thead>
// HTML-INDEX-NEXT:         <tbody>
// HTML-INDEX-NEXT:             <tr>
// HTML-INDEX-NEXT:                 <td><code>Circle</code></td>
// HTML-INDEX-NEXT:                 <td><code>0</code></td>
// HTML-INDEX-NEXT:                 <td>
// HTML-INDEX-NEXT:                   <p class="paragraph-container">
// HTML-INDEX-NEXT:                       Comment 1<br>
// HTML-INDEX-NEXT:                   </p>
// HTML-INDEX-NEXT:                 </td>
// HTML-INDEX-NEXT:             </tr>
// HTML-INDEX-NEXT:             <tr>
// HTML-INDEX-NEXT:                 <td><code>Rectangle</code></td>
// HTML-INDEX-NEXT:                 <td><code>1</code></td>
// HTML-INDEX-NEXT:                 <td>
// HTML-INDEX-NEXT:                   <p class="paragraph-container">
// HTML-INDEX-NEXT:                       Comment 2<br>
// HTML-INDEX-NEXT:                   </p>
// HTML-INDEX-NEXT:                 </td>
// HTML-INDEX-NEXT:             </tr>
// HTML-INDEX-NEXT:             <tr>
// HTML-INDEX-NEXT:                 <td><code>Triangle</code></td>
// HTML-INDEX-NEXT:                 <td><code>2</code></td>
// HTML-INDEX-NEXT:                 <td>
// HTML-INDEX-NEXT:                   <p class="paragraph-container">
// HTML-INDEX-NEXT:                       Comment 3<br>
// HTML-INDEX-NEXT:                   </p>
// HTML-INDEX-NEXT:                 </td>
// HTML-INDEX-NEXT:             </tr>
// HTML-INDEX-NEXT:         </tbody>
// HTML-INDEX-NEXT:     </table>
// HTML-INDEX:       <div class="nested-delimiter-container">
// HTML-INDEX-NEXT:           <p>Shape Types</p>
// HTML-INDEX-NEXT:       </div>
// HTML-INDEX:        </dl>

// HTML-INDEX-LABEL: <dl id="{{([0-9A-F]{40})}}" class="cpp enum">
// HTML-INDEX:     <div class="sig-code"><code class="language-cpp code-clang-doc">enum <strong>Size</strong> : uint8_t</code></div>
// HTML-INDEX:     <table class="table-wrapper">
// HTML-INDEX-NEXT:         <thead>
// HTML-INDEX-NEXT:             <tr>
// HTML-INDEX-NEXT:                 <th scope="col">Name</th>
// HTML-INDEX-NEXT:                 <th scope="col">Value</th>
// HTML-INDEX-NEXT:                 <th scope="col">Comments</th>
// HTML-INDEX-NEXT:             </tr>
// HTML-INDEX-NEXT:         </thead>
// HTML-INDEX-NEXT:         <tbody>
// HTML-INDEX-NEXT:             <tr>
// HTML-INDEX-NEXT:                 <td><code>Small</code></td>
// HTML-INDEX-NEXT:                 <td><code>0</code></td>
// HTML-INDEX-NEXT:                 <td>
// HTML-INDEX-NEXT:                   <p class="paragraph-container">
// HTML-INDEX-NEXT:                       A pearl.<br>
// HTML-INDEX-NEXT:                       Pearls are quite small.<br>
// HTML-INDEX-NEXT:                   </p>
// HTML-INDEX-NEXT:                   <p class="paragraph-container">
// HTML-INDEX-NEXT:                       Pearls are used in jewelry.<br>
// HTML-INDEX-NEXT:                   </p>
// HTML-INDEX-NEXT:                 </td>
// HTML-INDEX-NEXT:             </tr>
// HTML-INDEX-NEXT:             <tr>
// HTML-INDEX-NEXT:                 <td><code>Medium</code></td>
// HTML-INDEX-NEXT:                 <td><code>1</code></td>
// HTML-INDEX-NEXT:                 <td>
// HTML-INDEX-NEXT:                   <p class="paragraph-container">A tennis ball.</p>
// HTML-INDEX-NEXT:                 </td>
// HTML-INDEX-NEXT:             </tr>
// HTML-INDEX-NEXT:             <tr>
// HTML-INDEX-NEXT:                 <td><code>Large</code></td>
// HTML-INDEX-NEXT:                 <td><code>2</code></td>
// HTML-INDEX-NEXT:                 <td>
// HTML-INDEX-NEXT:                   <p class="paragraph-container">
// HTML-INDEX-NEXT:                       A football.<br>
// HTML-INDEX-NEXT:                   </p>
// HTML-INDEX-NEXT:                 </td>
// HTML-INDEX-NEXT:             </tr>
// HTML-INDEX-NEXT:         </tbody>
// HTML-INDEX-NEXT:     </table>
// HTML-INDEX:       <div class="nested-delimiter-container">
// HTML-INDEX-NEXT:           <p>Specify the size</p>
// HTML-INDEX-NEXT:       </div>
// HTML-INDEX:        </dl>

// HTML-INDEX-LABEL: <dl id="{{([0-9A-F]{40})}}" class="cpp enum">
// HTML-INDEX:     <div class="sig-code"><code class="language-cpp code-clang-doc">enum <strong></strong>(unnamed) : long long</code></div>
// HTML-INDEX:     <table class="table-wrapper">
// HTML-INDEX-NEXT:         <thead>
// HTML-INDEX-NEXT:             <tr>
// HTML-INDEX-NEXT:                 <th scope="col">Name</th>
// HTML-INDEX-NEXT:                 <th scope="col">Value</th>
// HTML-INDEX-NEXT:                 <th scope="col">Comments</th>
// HTML-INDEX-NEXT:             </tr>
// HTML-INDEX-NEXT:         </thead>
// HTML-INDEX-NEXT:         <tbody>
// HTML-INDEX-NEXT:             <tr>
// HTML-INDEX-NEXT:                 <td><code>BigVal</code></td>
// HTML-INDEX-NEXT:                 <td><code>999999999999</code></td>
// HTML-INDEX-NEXT:                 <td>
// HTML-INDEX-NEXT:                   <p class="paragraph-container">
// HTML-INDEX-NEXT:                       A very large value<br>
// HTML-INDEX-NEXT:                   </p>
// HTML-INDEX-NEXT:                 </td>
// HTML-INDEX-NEXT:             </tr>
// HTML-INDEX-NEXT:         </tbody>
// HTML-INDEX-NEXT:     </table>
// HTML-INDEX:       <div class="nested-delimiter-container">
// HTML-INDEX-NEXT:           <p>Very long number</p>
// HTML-INDEX-NEXT:       </div>
// HTML-INDEX:        </dl>

// HTML-INDEX-LABEL: <dl id="{{([0-9A-F]{40})}}" class="cpp enum">
// HTML-INDEX:     <div class="sig-code"><code class="language-cpp code-clang-doc">enum <strong>ColorUserSpecified</strong></code></div>
// HTML-INDEX:     <table class="table-wrapper">
// HTML-INDEX-NEXT:         <thead>
// HTML-INDEX-NEXT:             <tr>
// HTML-INDEX-NEXT:                 <th scope="col">Name</th>
// HTML-INDEX-NEXT:                 <th scope="col">Value</th>
// HTML-INDEX-NEXT:             </tr>
// HTML-INDEX-NEXT:         </thead>
// HTML-INDEX-NEXT:         <tbody>
// HTML-INDEX-NEXT:             <tr>
// HTML-INDEX-NEXT:                 <td><code>RedUserSpecified</code></td>
// HTML-INDEX-NEXT:                 <td><code>&#39;A&#39;</code></td>
// HTML-INDEX-NEXT:             </tr>
// HTML-INDEX-NEXT:             <tr>
// HTML-INDEX-NEXT:                 <td><code>GreenUserSpecified</code></td>
// HTML-INDEX-NEXT:                 <td><code>2</code></td>
// HTML-INDEX-NEXT:             </tr>
// HTML-INDEX-NEXT:             <tr>
// HTML-INDEX-NEXT:                 <td><code>BlueUserSpecified</code></td>
// HTML-INDEX-NEXT:                 <td><code>&#39;C&#39;</code></td>
// HTML-INDEX-NEXT:             </tr>
// HTML-INDEX-NEXT:         </tbody>
// HTML-INDEX-NEXT:     </table>
// HTML-INDEX:        </dl>

// HTML-PERM-LABEL:  <section id="Enums" class="section-container">
// HTML-PERM-NEXT:     <h2>Enumerations</h2>
// HTML-PERM-NEXT:     <dl id="{{([0-9A-F]{40})}}" class="cpp enum">
// HTML-PERM:     <div class="sig-code"><code class="language-cpp code-clang-doc">enum <strong></strong>(unnamed)</code></div>
// HTML-PERM:     <table class="table-wrapper">
// HTML-PERM-NEXT:         <thead>
// HTML-PERM-NEXT:             <tr>
// HTML-PERM-NEXT:                 <th scope="col">Name</th>
// HTML-PERM-NEXT:                 <th scope="col">Value</th>
// HTML-PERM-NEXT:                 <th scope="col">Comments</th>
// HTML-PERM-NEXT:             </tr>
// HTML-PERM-NEXT:         </thead>
// HTML-PERM-NEXT:         <tbody>
// HTML-PERM-NEXT:               <tr>
// HTML-PERM-NEXT:                   <td><code>Read</code></td>
// HTML-PERM-NEXT:                   <td><code>1</code></td>
// HTML-PERM-NEXT:                   <td>
// HTML-PERM-NEXT:                     <p class="paragraph-container">
// HTML-PERM-NEXT:                         Permission to READ r<br>
// HTML-PERM-NEXT:                     </p>
// HTML-PERM-NEXT:                   </td>
// HTML-PERM-NEXT:               </tr>
// HTML-PERM-NEXT:               <tr>
// HTML-PERM-NEXT:                   <td><code>Write</code></td>
// HTML-PERM-NEXT:                   <td><code>2</code></td>
// HTML-PERM-NEXT:                  <td>
// HTML-PERM-NEXT:                     <p class="paragraph-container">
// HTML-PERM-NEXT:                         Permission to WRITE w<br>
// HTML-PERM-NEXT:                     </p>
// HTML-PERM-NEXT:                   </td>
// HTML-PERM-NEXT:               </tr>
// HTML-PERM-NEXT:               <tr>
// HTML-PERM-NEXT:                   <td><code>Execute</code></td>
// HTML-PERM-NEXT:                   <td><code>4</code></td>
// HTML-PERM-NEXT:                   <td>
// HTML-PERM-NEXT:                     <p class="paragraph-container">
// HTML-PERM-NEXT:                         Permission to EXECUTE x<br>
// HTML-PERM-NEXT:                     </p>
// HTML-PERM-NEXT:                   </td>
// HTML-PERM-NEXT:               </tr>
// HTML-PERM-NEXT:           </tbody>
// HTML-PERM-NEXT:       </table>
// HTML-PERM:         <div class="nested-delimiter-container">
// HTML-PERM-NEXT:             <p>File permission flags</p>
// HTML-PERM-NEXT:         </div>
// HTML-PERM:        </section>

// HTML-ANIMAL-LABEL:   <section id="Enums" class="section-container">
// HTML-ANIMAL-NEXT:      <h2>Enumerations</h2>
// HTML-ANIMAL-NEXT:     <dl id="{{([0-9A-F]{40})}}" class="cpp enum">
// HTML-ANIMAL:     <div class="sig-code"><code class="language-cpp code-clang-doc">enum <strong>AnimalType</strong></code></div>
// HTML-ANIMAL:     <table class="table-wrapper">
// HTML-ANIMAL-NEXT:         <thead>
// HTML-ANIMAL-NEXT:             <tr>
// HTML-ANIMAL-NEXT:                 <th scope="col">Name</th>
// HTML-ANIMAL-NEXT:                 <th scope="col">Value</th>
// HTML-ANIMAL-NEXT:                 <th scope="col">Comments</th>
// HTML-ANIMAL-NEXT:             </tr>
// HTML-ANIMAL-NEXT:         </thead>
// HTML-ANIMAL-NEXT:         <tbody>
// HTML-ANIMAL-NEXT:                 <tr>
// HTML-ANIMAL-NEXT:                     <td><code>Dog</code></td>
// HTML-ANIMAL-NEXT:                     <td><code>0</code></td>
// HTML-ANIMAL-NEXT:                     <td>
// HTML-ANIMAL-NEXT:                       <p class="paragraph-container">
// HTML-ANIMAL-NEXT:                           Man&#39;s best friend<br>
// HTML-ANIMAL-NEXT:                       </p>
// HTML-ANIMAL-NEXT:                     </td>
// HTML-ANIMAL-NEXT:                 </tr>
// HTML-ANIMAL-NEXT:                 <tr>
// HTML-ANIMAL-NEXT:                     <td><code>Cat</code></td>
// HTML-ANIMAL-NEXT:                     <td><code>1</code></td>
// HTML-ANIMAL-NEXT:                     <td>
// HTML-ANIMAL-NEXT:                       <p class="paragraph-container">
// HTML-ANIMAL-NEXT:                           Man&#39;s other best friend<br>
// HTML-ANIMAL-NEXT:                       </p>
// HTML-ANIMAL-NEXT:                     </td>
// HTML-ANIMAL-NEXT:                 </tr>
// HTML-ANIMAL-NEXT:                 <tr>
// HTML-ANIMAL-NEXT:                     <td><code>Iguana</code></td>
// HTML-ANIMAL-NEXT:                     <td><code>2</code></td>
// HTML-ANIMAL-NEXT:                     <td>
// HTML-ANIMAL-NEXT:                       <p class="paragraph-container">
// HTML-ANIMAL-NEXT:                           A lizard<br>
// HTML-ANIMAL-NEXT:                       </p>
// HTML-ANIMAL-NEXT:                     </td>
// HTML-ANIMAL-NEXT:                 </tr>
// HTML-ANIMAL-NEXT:             </tbody>
// HTML-ANIMAL-NEXT:         </table>
// HTML-ANIMAL:             <div class="nested-delimiter-container">
// HTML-ANIMAL-NEXT:                 <p>specify what animal the class is</p>
// HTML-ANIMAL-NEXT:             </div>
// HTML-ANIMAL:        </dl>
// HTML-ANIMAL-NEXT:    </section>

// HTML-VEHICLES-LABEL: <dl id="{{([0-9A-F]{40})}}" class="cpp enum">
// HTML-VEHICLES:     <div class="sig-code"><code class="language-cpp code-clang-doc">enum <strong>Car</strong></code></div>
// HTML-VEHICLES:     <table class="table-wrapper">
// HTML-VEHICLES-NEXT:         <thead>
// HTML-VEHICLES-NEXT:             <tr>
// HTML-VEHICLES-NEXT:                 <th scope="col">Name</th>
// HTML-VEHICLES-NEXT:                 <th scope="col">Value</th>
// HTML-VEHICLES-NEXT:                 <th scope="col">Comments</th>
// HTML-VEHICLES-NEXT:             </tr>
// HTML-VEHICLES-NEXT:         </thead>
// HTML-VEHICLES-NEXT:         <tbody>
// HTML-VEHICLES-NEXT:              <tr>
// HTML-VEHICLES-NEXT:                  <td><code>Sedan</code></td>
// HTML-VEHICLES-NEXT:                  <td><code>0</code></td>
// HTML-VEHICLES-NEXT:                  <td>
// HTML-VEHICLES-NEXT:                    <p class="paragraph-container">
// HTML-VEHICLES-NEXT:                        Comment 1<br>
// HTML-VEHICLES-NEXT:                    </p>
// HTML-VEHICLES-NEXT:                  </td>
// HTML-VEHICLES-NEXT:              </tr>
// HTML-VEHICLES-NEXT:              <tr>
// HTML-VEHICLES-NEXT:                  <td><code>SUV</code></td>
// HTML-VEHICLES-NEXT:                  <td><code>1</code></td>
// HTML-VEHICLES-NEXT:                  <td>
// HTML-VEHICLES-NEXT:                    <p class="paragraph-container">
// HTML-VEHICLES-NEXT:                        Comment 2<br>
// HTML-VEHICLES-NEXT:                    </p>
// HTML-VEHICLES-NEXT:                  </td>
// HTML-VEHICLES-NEXT:              </tr>
// HTML-VEHICLES-NEXT:              <tr>
// HTML-VEHICLES-NEXT:                  <td><code>Pickup</code></td>
// HTML-VEHICLES-NEXT:                  <td><code>2</code></td>
// HTML-VEHICLES-NEXT:                  <td> -- </td>
// HTML-VEHICLES-NEXT:              </tr>
// HTML-VEHICLES-NEXT:              <tr>
// HTML-VEHICLES-NEXT:                  <td><code>Hatchback</code></td>
// HTML-VEHICLES-NEXT:                  <td><code>3</code></td>
// HTML-VEHICLES-NEXT:                  <td>
// HTML-VEHICLES-NEXT:                    <p class="paragraph-container">
// HTML-VEHICLES-NEXT:                        Comment 4<br>
// HTML-VEHICLES-NEXT:                    </p>
// HTML-VEHICLES-NEXT:                  </td>
// HTML-VEHICLES-NEXT:              </tr>
// HTML-VEHICLES-NEXT:          </tbody>
// HTML-VEHICLES-NEXT:      </table>
// HTML-VEHICLES:        <div class="nested-delimiter-container">
// HTML-VEHICLES-NEXT:           <p>specify type of car</p>
// HTML-VEHICLES-NEXT:        </div>
// HTML-VEHICLES:        </dl>
