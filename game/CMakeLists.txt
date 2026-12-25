# The Xbox game. This file builds the portable core and its tests, on Linux
# (GCC or Clang) and on Windows (MSVC):
#
#   cmake -S game -B build/game -DCMAKE_BUILD_TYPE=Release
#   cmake --build build/game -j
#   ctest --test-dir build/game --output-on-failure
#
# On Windows (Visual Studio generator) it also builds the D3D12 renderer and
# the desktop host (win32/). The Xbox app (uwp/) is a separate configure:
#
#   cmake -S game -B build/uwp -A x64 -DCMAKE_SYSTEM_NAME=WindowsStore -DCMAKE_SYSTEM_VERSION=10.0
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
add_library(trainer_core STATIC ${CORE_SOURCES} third_party/qrcodegen/qrcodegen.cpp)
# Meshes simplified in patches (core/mesh_patches.h): meshoptimizer 1.0, the parts of it that clusterlod.h needs.
file(GLOB MESHOPT_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/third_party/meshoptimizer/*.cpp)
add_library(meshopt STATIC ${MESHOPT_SOURCES})
target_include_directories(meshopt SYSTEM PUBLIC third_party/meshoptimizer)
target_link_libraries(trainer_core PRIVATE meshopt)
target_include_directories(trainer_core PUBLIC core third_party/raymath third_party/cgltf PRIVATE third_party/stb third_party/qrcodegen)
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

# The trainer through the handlebar bridge: Trainer Link over TCP (BSD
# sockets, or Winsock on Windows and the Xbox).
add_library(trainer_net STATIC net/bridge_central.cpp spike/spike.cpp)
target_include_directories(trainer_net PUBLIC net spike ${CMAKE_CURRENT_SOURCE_DIR}/../protocol)
target_link_libraries(trainer_net PUBLIC trainer_core)
if (WIN32)
  target_link_libraries(trainer_net PUBLIC ws2_32)
endif()

if (WIN32)
  # Direct3D 12. The HLSL is compiled by fxc at build time into headers.
  set(SHADER_OUT ${CMAKE_CURRENT_BINARY_DIR}/shaders)
  file(MAKE_DIRECTORY ${SHADER_OUT})
  set(SHADERS depth_vs:Vertex depth_ps:Pixel depth_solid_vs:Vertex depth_lin_ps:Pixel world_vs:Vertex world_ps:Pixel world_imp_vs:Vertex world_imp_ps:Pixel plant_ps:Pixel ground_ps:Pixel prepass_vs:Vertex prepass_ps:Pixel world_morph_vs:Vertex prepass_morph_vs:Vertex depth_morph_vs:Vertex grass_vs:Vertex grass2_vs:Vertex grass_ps:Pixel detail_vs:Vertex detail_prepass_vs:Vertex detail_depth_vs:Vertex water_ps:Pixel reflect_ps:Pixel shafts_ps:Pixel froxel_ps:Pixel particle_vs:Vertex particle_ps:Pixel canopy_vs:Vertex canopy_detail_vs:Vertex canopy_ps:Pixel post_vs:Vertex sky_vs:Vertex sky_ps:Pixel sky_lut_ps:Pixel
    ui_vs:Vertex ui_ps:Pixel
    blur_cs:Compute composite_cs:Compute bloom_down_cs:Compute bloom_up_cs:Compute exposure_cs:Compute
    ao_cs:Compute ao_blur_cs:Compute contact_cs:Compute cull_instances_cs:Compute cull_patches_cs:Compute cull_meshes_cs:Compute cull_clusters_cs:Compute pyramid_cs:Compute gi_cs:Compute gi_blur_cs:Compute canopy_cs:Compute sky_columns_cs:Compute sky_sun_cs:Compute sky_trace_cs:Compute resolve_cs:Compute upscale_cs:Compute mblur_cs:Compute froxel_cs:Compute grass_cull_cs:Compute
    cloud_noise_cs:Compute cloud_map_cs:Compute clouds_cs:Compute clouds_tc_cs:Compute)
  set(SHADER_FILES)
  foreach(s ${SHADERS})
    string(REPLACE ":" ";" parts ${s})
    list(GET parts 0 name)
    list(GET parts 1 type)
    set_source_files_properties(d3d12/${name}.hlsl PROPERTIES VS_SHADER_TYPE ${type} VS_SHADER_MODEL 5.0
      VS_SHADER_ENTRYPOINT main VS_SHADER_OUTPUT_HEADER_FILE ${SHADER_OUT}/${name}.h VS_SHADER_VARIABLE_NAME g_${name})
    list(APPEND SHADER_FILES d3d12/${name}.hlsl)
  endforeach()
  add_library(trainer_d3d12 STATIC d3d12/renderer.cpp d3d12/pipelines.cpp ${SHADER_FILES} d3d12/world.hlsli d3d12/wind.hlsli d3d12/wind_field.hlsli d3d12/sky_field.hlsli d3d12/sky_ambient.hlsli d3d12/sky_march.hlsli d3d12/ground_cache.hlsli d3d12/grass.hlsli d3d12/bark.hlsli d3d12/detail.hlsli d3d12/post.hlsli d3d12/post_cs.hlsli d3d12/cull.hlsli d3d12/atmosphere.hlsli d3d12/clouds.hlsli d3d12/cloud_shape.hlsli d3d12/cloud_shape_stubs.hlsli d3d12/mirror.hlsli d3d12/stream_water.hlsli d3d12/open_water.hlsli d3d12/tone.hlsli d3d12/farcover.hlsli d3d12/froxel.hlsli d3d12/resolve.hlsli)
  set_source_files_properties(d3d12/world.hlsli d3d12/wind.hlsli d3d12/wind_field.hlsli d3d12/sky_field.hlsli d3d12/sky_ambient.hlsli d3d12/sky_march.hlsli d3d12/ground_cache.hlsli d3d12/grass.hlsli d3d12/bark.hlsli d3d12/detail.hlsli d3d12/post.hlsli d3d12/post_cs.hlsli d3d12/cull.hlsli d3d12/atmosphere.hlsli d3d12/clouds.hlsli d3d12/cloud_shape.hlsli d3d12/cloud_shape_stubs.hlsli d3d12/mirror.hlsli d3d12/stream_water.hlsli d3d12/open_water.hlsli d3d12/tone.hlsli d3d12/farcover.hlsli d3d12/froxel.hlsli d3d12/resolve.hlsli PROPERTIES HEADER_FILE_ONLY TRUE)
  target_link_libraries(trainer_d3d12 PUBLIC trainer_core)
  target_include_directories(trainer_d3d12 PUBLIC d3d12 PRIVATE ${SHADER_OUT} third_party/stb)
  target_compile_definitions(trainer_d3d12 PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN PRIVATE _CRT_SECURE_NO_WARNINGS)
  target_link_libraries(trainer_d3d12 PUBLIC d3d12 dxgi)
  # The sound, through XAudio2 2.9 (in Windows 10 and the Xbox).
  add_library(trainer_audio STATIC xaudio/audio_out.cpp)
  target_include_directories(trainer_audio PUBLIC xaudio)
  target_compile_definitions(trainer_audio PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  target_link_libraries(trainer_audio PUBLIC xaudio2)
endif()

if (WINDOWS_STORE)
  # The Xbox app. No tests here: they run in the desktop and Linux builds.
  # Each at 100% and 200% scale (the console picks).
  set(UWP_ASSETS)
  foreach(a StoreLogo Square150x150Logo Square44x44Logo Wide310x150Logo SplashScreen)
    list(APPEND UWP_ASSETS uwp/Assets/${a}.png uwp/Assets/${a}.scale-200.png)
  endforeach()
  set_source_files_properties(${UWP_ASSETS} PROPERTIES VS_DEPLOYMENT_CONTENT 1 VS_DEPLOYMENT_LOCATION Assets)
  # The game's data goes in the package, at the same paths under its
  # install folder as under game/ (setDataRoot).
  file(GLOB UWP_MODELS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/assets/models/*.glb)
  # (The boulders in patches, core/patches.h: a few files of their own.)
  file(GLOB UWP_PATCHES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/assets/models/*.patches)
  set_source_files_properties(${UWP_PATCHES} PROPERTIES VS_DEPLOYMENT_CONTENT 1 VS_DEPLOYMENT_LOCATION "assets\\models")
  file(GLOB UWP_COURSES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/courses/*.json)
  file(GLOB UWP_FONTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/assets/fonts/*.ttf)
  set_source_files_properties(${UWP_FONTS} PROPERTIES VS_DEPLOYMENT_CONTENT 1 VS_DEPLOYMENT_LOCATION "assets\\fonts")
  set(UWP_UI ${CMAKE_CURRENT_SOURCE_DIR}/assets/ui/places.jpg)
  set_source_files_properties(${UWP_UI} PROPERTIES VS_DEPLOYMENT_CONTENT 1 VS_DEPLOYMENT_LOCATION "assets\\ui")
  file(GLOB UWP_SOUNDS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/assets/sounds/*.ogg ${CMAKE_CURRENT_SOURCE_DIR}/assets/sounds/CREDITS.md)
  set_source_files_properties(${UWP_SOUNDS} PROPERTIES VS_DEPLOYMENT_CONTENT 1 VS_DEPLOYMENT_LOCATION "assets\\sounds")
  # The models go in as one pack (cmake/pack_models.cmake), not 547 files:
  # far quicker to read off the console's hard disk (core/meshes.cpp,
  # readPack). Made when configuring, so they are plain files to the
  # package; a model changed (or the script) configures again.
  set(MODEL_PACK_DIR ${CMAKE_CURRENT_BINARY_DIR}/modelpack)
  execute_process(COMMAND ${CMAKE_COMMAND} -DMODELS_DIR=${CMAKE_CURRENT_SOURCE_DIR}/assets/models -DOUT_DIR=${MODEL_PACK_DIR}
                          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/pack_models.cmake
                  RESULT_VARIABLE pack_failed)
  if (pack_failed)
    message(FATAL_ERROR "Packing the models failed")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${UWP_MODELS} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/pack_models.cmake)
  set(MODEL_PACK ${MODEL_PACK_DIR}/models.pack ${MODEL_PACK_DIR}/models.idx)
  set_source_files_properties(${MODEL_PACK} PROPERTIES VS_DEPLOYMENT_CONTENT 1 VS_DEPLOYMENT_LOCATION "assets\\models")
  set_source_files_properties(${UWP_COURSES} PROPERTIES VS_DEPLOYMENT_CONTENT 1 VS_DEPLOYMENT_LOCATION courses)
  # The photo materials, built before configuring (tools/materials.py); none is fine, the game draws plain.
  file(GLOB UWP_MATERIALS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/assets/materials/*.dds ${CMAKE_CURRENT_SOURCE_DIR}/assets/materials/impostors.json)
  # A lean test package (tools/xbox_build.py --lean): no materials in it
  # (~90% of its 560 MB), so it packages and installs in seconds; they go
  # into the game's LocalState once, and again only when they change
  # (tools/xbox.py sync-assets; paths.h materialsRoot). Never for CI.
  option(TRAINER_LEAN_PACKAGE "Leave the photo materials out of the package" OFF)
  if (TRAINER_LEAN_PACKAGE)
    set(UWP_MATERIALS)
  endif()
  set_source_files_properties(${UWP_MATERIALS} PROPERTIES VS_DEPLOYMENT_CONTENT 1 VS_DEPLOYMENT_LOCATION "assets\\materials")
  # Real places (tools/places/build_place.py): each folder's land and map, under places\<id>.
  file(GLOB UWP_PLACES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/places/*/place.json ${CMAKE_CURRENT_SOURCE_DIR}/places/*/*.r16)
  foreach(f ${UWP_PLACES})
    get_filename_component(dir ${f} DIRECTORY)
    get_filename_component(id ${dir} NAME)
    set_source_files_properties(${f} PROPERTIES VS_DEPLOYMENT_CONTENT 1 VS_DEPLOYMENT_LOCATION "places\\${id}")
  endforeach()
  add_executable(CycleTrainer WIN32 uwp/app.cpp uwp/http_winrt.cpp uwp/Package.appxmanifest ${UWP_ASSETS} ${MODEL_PACK} ${UWP_PATCHES} ${UWP_COURSES} ${UWP_PLACES} ${UWP_FONTS} ${UWP_UI} ${UWP_SOUNDS} ${UWP_MATERIALS})
  target_link_libraries(CycleTrainer PRIVATE trainer_net trainer_d3d12 trainer_audio)
  target_compile_options(CycleTrainer PRIVATE /EHsc)
  # C++/WinRT under C++17 pulls in the deprecated experimental coroutines.
  set_target_properties(CycleTrainer PROPERTIES CXX_STANDARD 20)
  return()
endif()

if (WIN32)
  # The desktop host: the same renderer and bridge client in a window, or
  # with --shot, straight to a PNG.
  add_executable(trainer_desktop win32/main.cpp win32/http_winhttp.cpp)
  target_link_libraries(trainer_desktop PRIVATE trainer_net trainer_d3d12 trainer_audio xinput winhttp)
endif()

# Tests: ctest --test-dir <build>
enable_testing()
set(CORE_TESTS
  atmosphere benchmark bests biomes calibrate camera cascades choice companion perches control detail early_menu fauna feel frame_stats ftms ftp game gpu_probe grass graphics guidance heart_rate hr_zones perf_report
  hud landform leaf_sprays legible line_choice lod models mud obstacle oddity rewards ride_keep ride_log rider_dirt rider_lean riders riding_line route shading skylight shot_list singletrack plant_settle sound soundscape stage_demo stream_sim suggest today tour water_sheet trail_character trail_earth
  title_card title_ride training wake rut walls weather wind sky_map ground_cache workout world lighting erosion
  herds geo_cull patches mesh_patches)
foreach(t ${CORE_TESTS})
  add_executable(${t}_test tests/${t}_test.cpp)
  target_include_directories(${t}_test PRIVATE tests third_party/stb)
  target_link_libraries(${t}_test PRIVATE trainer_core)
  target_compile_definitions(${t}_test PRIVATE TRAINER_ROOT="${CMAKE_CURRENT_SOURCE_DIR}" TEST_TMP="${CMAKE_CURRENT_BINARY_DIR}")
  add_test(NAME ${t} COMMAND ${t}_test)
endforeach()

# BridgeCentral against tools/fakebridge.py, over real sockets.
find_package(Python3 COMPONENTS Interpreter)
if (Python3_Interpreter_FOUND)
  add_executable(bridge_test tests/bridge_test.cpp)
  target_link_libraries(bridge_test PRIVATE trainer_net)
  target_compile_definitions(bridge_test PRIVATE TEST_TMP="${CMAKE_CURRENT_BINARY_DIR}" TRAINER_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    PYTHON="${Python3_EXECUTABLE}" FAKEBRIDGE="${CMAKE_CURRENT_SOURCE_DIR}/../tools/fakebridge.py")
  add_test(NAME bridge COMMAND bridge_test)
  set_tests_properties(bridge PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
endif()
