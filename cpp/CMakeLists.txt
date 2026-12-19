cmake_minimum_required(VERSION 3.14)
project(svm_runtime VERSION 0.5.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Threads REQUIRED)

add_library(svm_runtime src/runtime.cpp)
target_include_directories(svm_runtime PUBLIC include)
target_link_libraries(svm_runtime PUBLIC Threads::Threads)
if(MSVC)
  target_compile_options(svm_runtime PRIVATE /W4)
else()
  target_compile_options(svm_runtime PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wno-sign-conversion)
endif()

add_executable(svm_compose tools/svm_compose.cpp)
target_link_libraries(svm_compose PRIVATE svm_runtime)
