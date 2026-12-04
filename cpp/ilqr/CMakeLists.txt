add_library(cenovec_ilqr STATIC ilqr.cpp)
target_include_directories(cenovec_ilqr PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(cenovec_ilqr PUBLIC cenovec_eigen PRIVATE cenovec_warnings)

add_executable(ilqr_example example.cpp)
target_link_libraries(ilqr_example PRIVATE cenovec_ilqr cenovec_warnings)

if(CENOVEC_BUILD_TESTS)
  add_executable(ilqr_tests tests/ilqr_test.cpp)
  target_link_libraries(ilqr_tests PRIVATE cenovec_ilqr cenovec_test_support cenovec_warnings)
  gtest_discover_tests(ilqr_tests DISCOVERY_MODE PRE_TEST)
endif()
