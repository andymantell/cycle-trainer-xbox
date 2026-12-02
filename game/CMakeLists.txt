# The Xbox game. This file builds the portable core and its tests, on Linux
# (GCC or Clang) and on Windows (MSVC):
#
#   cmake -S game -B build/game -DCMAKE_BUILD_TYPE=Release
#   cmake --build build/game -j
#   ctest --test-dir build/game --output-on-failure
#
# The Windows hosts (uwp/, win32/) and the D3D12 renderer are added by their
# own steps when they land.
cmake_minimum_required(VERSION 3.20)
project(cycle_trainer_xbox LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

include(FetchContent)
FetchContent_Declare(json URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(json)

set(TRAINER_VERSION "dev" CACHE STRING "Version this build reports")

# Game logic with no platform includes: courses, rides, trainer control,
# the world builders (meshes on the CPU), FTMS over the BleCentral
# interface. Everything the hosts and tests link.
file(GLOB CORE_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/core/*.cpp)
add_library(trainer_core STATIC ${CORE_SOURCES})
target_include_directories(trainer_core PUBLIC core third_party/raymath third_party/cgltf)
target_link_libraries(trainer_core PUBLIC nlohmann_json::nlohmann_json)
find_package(Threads REQUIRED)
target_link_libraries(trainer_core PUBLIC Threads::Threads)
target_compile_definitions(trainer_core PRIVATE TRAINER_DATA="${CMAKE_CURRENT_SOURCE_DIR}" TRAINER_VERSION="${TRAINER_VERSION}")
if (MSVC)
  target_compile_options(trainer_core PUBLIC /utf-8 /bigobj)
  target_compile_definitions(trainer_core PUBLIC _USE_MATH_DEFINES NOMINMAX _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(trainer_core PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
endif()

# Tests: ctest --test-dir <build>
enable_testing()
set(CORE_TESTS
  benchmark bests biomes calibrate camera control frame_stats ftms ftp graphics guidance heart_rate hr_zones
  landform legible lod models obstacle rewards ride_keep ride_log rider_lean route shading singletrack suggest
  title_ride training workout world)
foreach(t ${CORE_TESTS})
  add_executable(${t}_test tests/${t}_test.cpp)
  target_include_directories(${t}_test PRIVATE tests)
  target_link_libraries(${t}_test PRIVATE trainer_core)
  target_compile_definitions(${t}_test PRIVATE TRAINER_ROOT="${CMAKE_CURRENT_SOURCE_DIR}" TEST_TMP="${CMAKE_CURRENT_BINARY_DIR}")
  add_test(NAME ${t} COMMAND ${t}_test)
endforeach()

# The trainer through the handlebar bridge: Trainer Link over TCP (BSD
# sockets, or Winsock on Windows and the Xbox).
add_library(trainer_net STATIC net/bridge_central.cpp)
target_include_directories(trainer_net PUBLIC net ${CMAKE_CURRENT_SOURCE_DIR}/../protocol)
target_link_libraries(trainer_net PUBLIC trainer_core)
if (WIN32)
  target_link_libraries(trainer_net PUBLIC ws2_32)
endif()

# BridgeCentral against tools/fakebridge.py, over real sockets.
find_package(Python3 COMPONENTS Interpreter)
if (Python3_Interpreter_FOUND)
  add_executable(bridge_test tests/bridge_test.cpp)
  target_link_libraries(bridge_test PRIVATE trainer_net)
  target_compile_definitions(bridge_test PRIVATE TEST_TMP="${CMAKE_CURRENT_BINARY_DIR}"
    PYTHON="${Python3_EXECUTABLE}" FAKEBRIDGE="${CMAKE_CURRENT_SOURCE_DIR}/../tools/fakebridge.py")
  add_test(NAME bridge COMMAND bridge_test)
  set_tests_properties(bridge PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
endif()
