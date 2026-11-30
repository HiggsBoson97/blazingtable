cmake_minimum_required(VERSION 3.25)
project(blazingtable VERSION 0.1.1 LANGUAGES C CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

if(NOT APPLE OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "arm64")
  message(FATAL_ERROR "blazingtable targets Apple Silicon (arm64 macOS) exclusively.")
endif()

option(BLAZINGTABLE_NATIVE_CPU "Optimize specifically for the host Apple Silicon CPU (-mcpu=native)" OFF)
option(BLAZINGTABLE_BUILD_BENCH "Build synthetic benchmark & parity utilities" ON)

if(BLAZINGTABLE_NATIVE_CPU)
  add_compile_options(-O3 -mcpu=native -fno-math-errno)
else()
  add_compile_options(-O3 -mcpu=apple-m1 -fno-math-errno)
endif()

add_compile_definitions(BLAZINGTABLE_VERSION="${PROJECT_VERSION}")

find_package(ZLIB REQUIRED)
if(BLAZINGTABLE_BUILD_BENCH)
  find_package(PNG REQUIRED)
endif()

# Locate Homebrew prefix cleanly (works both standalone and inside `brew install`)
if(DEFINED ENV{HOMEBREW_PREFIX} AND NOT "$ENV{HOMEBREW_PREFIX}" STREQUAL "")
  set(HOMEBREW_PREFIX "$ENV{HOMEBREW_PREFIX}")
else()
  set(HOMEBREW_PREFIX "/opt/homebrew")
endif()

include_directories(
  ${CMAKE_SOURCE_DIR}/src
  ${HOMEBREW_PREFIX}/include
  ${HOMEBREW_PREFIX}/opt/libraw/include
  ${HOMEBREW_PREFIX}/opt/pugixml/include
  ${HOMEBREW_PREFIX}/opt/jpeg-turbo/include
)
link_directories(
  ${HOMEBREW_PREFIX}/lib
  ${HOMEBREW_PREFIX}/opt/libraw/lib
  ${HOMEBREW_PREFIX}/opt/pugixml/lib
  ${HOMEBREW_PREFIX}/opt/jpeg-turbo/lib
)

# -----------------------------------------------------------------------------
# Precompile Metal spatial compute shaders -> spatial_kernels.metallib
# -----------------------------------------------------------------------------
set(METAL_SRC "${CMAKE_SOURCE_DIR}/src/metal/spatial_kernels.metal")
set(METAL_AIR "${CMAKE_BINARY_DIR}/spatial_kernels.air")
set(METAL_LIB "${CMAKE_BINARY_DIR}/spatial_kernels.metallib")

add_custom_command(
  OUTPUT "${METAL_AIR}"
  COMMAND xcrun -sdk macosx metal -O2 -c "${METAL_SRC}" -o "${METAL_AIR}"
  DEPENDS "${METAL_SRC}"
  COMMENT "Compiling Metal shaders -> spatial_kernels.air"
)
add_custom_command(
  OUTPUT "${METAL_LIB}"
  COMMAND xcrun -sdk macosx metallib "${METAL_AIR}" -o "${METAL_LIB}"
  DEPENDS "${METAL_AIR}"
  COMMENT "Linking Metal library -> spatial_kernels.metallib"
)
add_custom_target(spatial_metallib ALL DEPENDS "${METAL_LIB}")

# -----------------------------------------------------------------------------
# Core Native Apple Silicon Engine Library (Zero OpenCL / OpenMP / ONNX / GTK)
# -----------------------------------------------------------------------------
add_library(blazingtable_core STATIC
  src/core/raw_loader.mm
  src/core/xmp_parser.cpp
  src/metal/shader_fuser.mm
  src/metal/metal_engine.mm
  src/silicon/ane_engine.mm
  src/silicon/media_export.mm
  src/bridge/bt_capi.mm
)
target_compile_options(blazingtable_core PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
target_link_libraries(blazingtable_core PUBLIC
  raw_r
  pugixml
  turbojpeg
  ZLIB::ZLIB
  "-framework Metal"
  "-framework Foundation"
  "-framework CoreGraphics"
  "-framework ImageIO"
  "-framework CoreVideo"
  "-framework IOSurface"
  "-framework CoreML"
  "-framework Vision"
  "-framework UniformTypeIdentifiers"
  "-framework Accelerate"
)
add_dependencies(blazingtable_core spatial_metallib)

# -----------------------------------------------------------------------------
# Native CLIs & Benchmarks
# -----------------------------------------------------------------------------
add_executable(blazingtable-cli src/cli/main.mm)
target_compile_options(blazingtable-cli PRIVATE -fobjc-arc)
target_link_libraries(blazingtable-cli PRIVATE blazingtable_core)

add_executable(blazingtable-bench src/cli/bench_slider.mm)
target_compile_options(blazingtable-bench PRIVATE -fobjc-arc)
target_link_libraries(blazingtable-bench PRIVATE blazingtable_core)

add_executable(blazingtable-batch src/cli/batch_runner.mm)
target_compile_options(blazingtable-batch PRIVATE -fobjc-arc)
target_link_libraries(blazingtable-batch PRIVATE blazingtable_core)

# -----------------------------------------------------------------------------
# Native Swift 6 + AppKit + MTKView macOS GUI App & Blazingtable.app Bundle
# -----------------------------------------------------------------------------
set(SWIFT_APP_BIN "${CMAKE_BINARY_DIR}/Blazingtable")
set(APP_BUNDLE "${CMAKE_BINARY_DIR}/Blazingtable.app")
configure_file(
  "${CMAKE_SOURCE_DIR}/src/app/Info.plist.in"
  "${CMAKE_BINARY_DIR}/Info.plist"
  @ONLY
)

add_custom_command(
  OUTPUT "${SWIFT_APP_BIN}"
  COMMAND swiftc -O
          -import-objc-header "${CMAKE_SOURCE_DIR}/src/bridge/bt_capi.h"
          "${CMAKE_SOURCE_DIR}/src/app/BlazingtableApp.swift"
          "$<TARGET_FILE:blazingtable_core>"
          -L "${HOMEBREW_PREFIX}/lib"
          -L "${HOMEBREW_PREFIX}/opt/libraw/lib" -lraw_r
          -L "${HOMEBREW_PREFIX}/opt/pugixml/lib" -lpugixml
          -L "${HOMEBREW_PREFIX}/opt/jpeg-turbo/lib" -lturbojpeg
          -lz -lc++
          -framework AppKit -framework Metal -framework MetalKit -framework QuartzCore
          -framework Foundation -framework CoreGraphics -framework ImageIO
          -framework CoreVideo -framework IOSurface -framework CoreML -framework Vision
          -framework UniformTypeIdentifiers -framework Accelerate
          -o "${SWIFT_APP_BIN}"
  DEPENDS blazingtable_core "${CMAKE_SOURCE_DIR}/src/app/BlazingtableApp.swift" "${CMAKE_SOURCE_DIR}/src/bridge/bt_capi.h"
  COMMENT "Building native Swift 6 + AppKit + MTKView GUI -> Blazingtable"
)

add_custom_command(
  OUTPUT "${APP_BUNDLE}/Contents/MacOS/Blazingtable"
  COMMAND ${CMAKE_COMMAND} -E make_directory "${APP_BUNDLE}/Contents/MacOS" "${APP_BUNDLE}/Contents/Resources"
  COMMAND ${CMAKE_COMMAND} -E copy "${SWIFT_APP_BIN}" "${APP_BUNDLE}/Contents/MacOS/Blazingtable"
  COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_BINARY_DIR}/Info.plist" "${APP_BUNDLE}/Contents/Info.plist"
  COMMAND ${CMAKE_COMMAND} -E copy "${METAL_LIB}" "${APP_BUNDLE}/Contents/Resources/spatial_kernels.metallib"
  DEPENDS "${SWIFT_APP_BIN}" "${METAL_LIB}" "${CMAKE_BINARY_DIR}/Info.plist"
  COMMENT "Bundling native macOS app -> Blazingtable.app"
)
add_custom_target(blazingtable_app ALL DEPENDS "${APP_BUNDLE}/Contents/MacOS/Blazingtable")

# Benchmark & parity utilities
if(BLAZINGTABLE_BUILD_BENCH)
  add_executable(gen_torture_dng bench/gen_torture_dng.cpp)

  add_executable(parity_check bench/parity_check.cpp)
  target_link_libraries(parity_check PRIVATE PNG::PNG)

  add_executable(m4_roofline bench/m4_roofline.mm)
  target_link_libraries(m4_roofline PRIVATE "-framework Metal" "-framework Foundation")
  target_compile_options(m4_roofline PRIVATE -fobjc-arc)
endif()

# -----------------------------------------------------------------------------
# Standard Install Rules (Homebrew, `make install`, Release Tarball)
# -----------------------------------------------------------------------------
include(GNUInstallDirs)
install(TARGETS blazingtable-cli blazingtable-batch blazingtable-bench
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(FILES "${METAL_LIB}"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/blazingtable"
)
install(DIRECTORY "${APP_BUNDLE}"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/blazingtable"
  USE_SOURCE_PERMISSIONS
)


