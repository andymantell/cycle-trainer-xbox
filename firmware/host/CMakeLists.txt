# The firmware's portable code, built and tested on a PC.
#   cmake -S firmware/host -B build/firmware-host && cmake --build build/firmware-host
#   ctest --test-dir build/firmware-host --output-on-failure
cmake_minimum_required(VERSION 3.16)
project(bridge_host CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(MSVC)
  add_compile_options(/W4)
else()
  add_compile_options(-Wall -Wextra -Werror)
endif()

set(CORE ${CMAKE_CURRENT_SOURCE_DIR}/../lib/bridge_core)
set(PROTOCOL ${CMAKE_CURRENT_SOURCE_DIR}/../../protocol)
file(GLOB CORE_SOURCES ${CORE}/*.cpp)
add_library(bridge_core STATIC ${CORE_SOURCES} fake_trainer.cpp)
target_include_directories(bridge_core PUBLIC ${CORE} ${PROTOCOL} ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(bridge_sim bridge_sim.cpp)
target_link_libraries(bridge_sim bridge_core)

enable_testing()
file(GLOB TESTS ${CMAKE_CURRENT_SOURCE_DIR}/../test/test_*.cpp)
foreach(t ${TESTS})
  get_filename_component(name ${t} NAME_WE)
  add_executable(${name} ${t})
  target_link_libraries(${name} bridge_core)
  add_test(NAME ${name} COMMAND ${name})
endforeach()

add_executable(ui_preview ui_preview.cpp)
target_link_libraries(ui_preview bridge_core)
