// RUN: rm -rf %t && mkdir -p %t
// RUN: clang-doc --format=md --pretty-json --doxygen --output=%t --executor=standalone %S/../Inputs/enum.cpp
// RUN: FileCheck %s < %t/md/GlobalNamespace/index.md --check-prefix=MD-INDEX
// RUN: FileCheck %s < %t/md/GlobalNamespace/_ZTV7Animals.md --check-prefix=MD-ANIMAL
// RUN: FileCheck %s < %t/md/GlobalNamespace/_ZTV7Traffic.md --check-prefix=MD-TRAFFIC
// RUN: FileCheck %s < %t/md/Vehicles/index.md --check-prefix=MD-VEHICLES

// MD-INDEX: ## Enums
// MD-INDEX: | enum Color |
// MD-INDEX: --
// MD-INDEX: | Red |
// MD-INDEX: | Green |
// MD-INDEX: | Blue |
// MD-INDEX: **brief** For specifying RGB colors

// MD-INDEX: | enum class Shapes |
// MD-INDEX: --
// MD-INDEX: | Circle |
// MD-INDEX: | Rectangle |
// MD-INDEX: | Triangle |
// MD-INDEX: **brief** Shape Types

// MD-INDEX: | enum Size : uint8_t |
// MD-INDEX: --
// MD-INDEX: | Small |
// MD-INDEX: | Medium |
// MD-INDEX: | Large |
// MD-INDEX: **brief** Specify the size

// MD-INDEX: | enum ColorUserSpecified |
// MD-INDEX: --
// MD-INDEX: | RedUserSpecified |
// MD-INDEX: | GreenUserSpecified |
// MD-INDEX: | BlueUserSpecified |

// MD-ANIMAL: # class Animals
// MD-ANIMAL: ## Enums
// MD-ANIMAL: | enum AnimalType |
// MD-ANIMAL: --
// MD-ANIMAL: | Dog |
// MD-ANIMAL: | Cat |
// MD-ANIMAL: | Iguana |
// MD-ANIMAL: **brief** specify what animal the class is

// MD-TRAFFIC: # class Traffic
// MD-TRAFFIC: ## Enums
// MD-TRAFFIC: | enum class Light : unsigned char |
// MD-TRAFFIC: --
// MD-TRAFFIC: | Stop |
// MD-TRAFFIC: | Go |

// MD-VEHICLES: # namespace Vehicles
// MD-VEHICLES: ## Enums
// MD-VEHICLES: | enum Car |
// MD-VEHICLES: --
// MD-VEHICLES: | Sedan |
// MD-VEHICLES: | SUV |
// MD-VEHICLES: | Pickup |
// MD-VEHICLES: | Hatchback |
// MD-VEHICLES: **brief** specify type of car
