cmake_minimum_required(VERSION 3.24)
project(cenovec_cpp VERSION 0.1.0 DESCRIPTION "Reference C++ implementations of algorithms the Cenovec site runs in TypeScript" LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# No fast-math and no fused multiply-add contraction: the tests compare against numbers the TypeScript computed with
# plain IEEE operations, and the library should do the same operations in the same order.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set(CENOVEC_FP_FLAGS -ffp-contract=off)
endif()

option(CENOVEC_BUILD_TESTS "Build the tests (fetches GoogleTest and nlohmann/json)" ON)

# The warnings every target of ours is built with; third-party code is not.
add_library(cenovec_warnings INTERFACE)
if(MSVC)
  target_compile_options(cenovec_warnings INTERFACE /W4 /WX)
else()
  target_compile_options(cenovec_warnings INTERFACE -Wall -Wextra -Wpedantic -Werror ${CENOVEC_FP_FLAGS})
endif()

include(cmake/dependencies.cmake)

# Before the subdirectories: each registers its tests with CTest when it is added.
if(CENOVEC_BUILD_TESTS)
  enable_testing()
endif()

add_subdirectory(ilqr)
add_subdirectory(hybrid_astar)
