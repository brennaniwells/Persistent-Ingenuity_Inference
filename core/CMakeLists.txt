cmake_minimum_required(VERSION 3.20)
project(lattice_core CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(lattice_core_lib STATIC
    ir_loader.cpp
    fusion.cpp
)
target_include_directories(lattice_core_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(lattice_core main.cpp)
target_link_libraries(lattice_core PRIVATE lattice_core_lib)

# Build check:
#   cd core && cmake -B build && cmake --build build
#   ./build/lattice_core ../graph.json
