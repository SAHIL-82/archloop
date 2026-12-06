cmake_minimum_required(VERSION 3.16)
project(archloop_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-O3 -march=native -Wall)

include(FetchContent)
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(benchmark
  GIT_REPOSITORY https://github.com/google/benchmark.git
  GIT_TAG v1.9.1)
FetchContent_MakeAvailable(benchmark)

add_library(engine_headers INTERFACE)
target_include_directories(engine_headers INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(dataset_gen src/dataset_gen.cpp)
target_link_libraries(dataset_gen PRIVATE engine_headers)

foreach(tgt verifier executor)
  add_executable(${tgt} src/${tgt}.cpp)
  target_link_libraries(${tgt} PRIVATE engine_headers)
endforeach()
add_executable(bench_runner src/bench_runner.cpp)
target_link_libraries(bench_runner PRIVATE engine_headers benchmark::benchmark)
