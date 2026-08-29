cmake_minimum_required(VERSION 3.20)
project(lattice_core CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(lattice_core STATIC
    ir_loader.cpp
)
target_include_directories(lattice_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
