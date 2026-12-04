# Third-party code, fetched at configure time and pinned to a release tag (licenses: THIRD_PARTY_NOTICES.md).
include(FetchContent)

# Eigen 3.4.0 (MPL-2.0): header-only. Its own CMake project would add tests and documentation targets, so only the
# source is fetched (SOURCE_SUBDIR names a directory that has no CMakeLists.txt) and the headers are exposed as a
# SYSTEM include directory, which keeps our -Werror from applying to them.
FetchContent_Declare(
  eigen
  GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
  GIT_TAG 3.4.0
  GIT_SHALLOW TRUE
  SOURCE_SUBDIR cenovec-no-cmake)
FetchContent_MakeAvailable(eigen)
add_library(cenovec_eigen INTERFACE)
target_include_directories(cenovec_eigen SYSTEM INTERFACE ${eigen_SOURCE_DIR})

if(CENOVEC_BUILD_TESTS)
  # GoogleTest 1.15.2 (BSD-3-Clause).
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.15.2
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(googletest)

  # nlohmann/json 3.11.3 (MIT): header-only, used to read the fixtures.
  FetchContent_Declare(
    nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.11.3
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR cenovec-no-cmake)
  FetchContent_MakeAvailable(nlohmann_json)
  add_library(cenovec_json INTERFACE)
  target_include_directories(cenovec_json SYSTEM INTERFACE ${nlohmann_json_SOURCE_DIR}/include)

  # What the parity tests share: the fixture loader and the tolerance bookkeeping.
  add_library(cenovec_test_support INTERFACE)
  target_include_directories(cenovec_test_support INTERFACE ${CMAKE_SOURCE_DIR}/test_support)
  target_compile_definitions(cenovec_test_support INTERFACE CENOVEC_FIXTURE_DIR="${CMAKE_SOURCE_DIR}/tests/fixtures")
  target_link_libraries(cenovec_test_support INTERFACE GTest::gtest_main cenovec_json)

  include(GoogleTest)
endif()
