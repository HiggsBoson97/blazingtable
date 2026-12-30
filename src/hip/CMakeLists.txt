# =============================================================================
# Blazingtable — HIP (ROCm) kernel library
#
# Standalone-usable and safe under add_subdirectory(src/hip) from the B5 HIP
# engine: it declares one object library, `bt_hip_p0`, holding the 31 FP32 P0
# kernels and their thin extern "C" host launchers.
#
# Numerics are locked to IEEE FP32: -O3 -fno-fast-math -ffp-contract=off.
# --use_fast_math / -ffast-math / -Ofast are never added — the Metal pipeline
# and the HIP pipeline must agree inside dE2000 p99 <= 0.05, which fast-math
# reassociation would break.
# =============================================================================
cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(blazingtable_hip LANGUAGES CXX HIP)
endif()

# Target AMD GPU: gfx1103 = RDNA3 (Radeon 780M), wave32.
set(BT_HIP_ARCH "gfx1103" CACHE STRING "AMD GPU architecture for the HIP kernels")

set(BT_HIP_NUMERIC_FLAGS -O3 -fno-fast-math -ffp-contract=off -std=c++20)

add_library(bt_hip_p0 OBJECT p0_fp32_kernels.hip)
set_source_files_properties(p0_fp32_kernels.hip PROPERTIES LANGUAGE HIP)
set_target_properties(bt_hip_p0 PROPERTIES
  HIP_ARCHITECTURES "${BT_HIP_ARCH}"
  POSITION_INDEPENDENT_CODE ON)
target_include_directories(bt_hip_p0 PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/../gpu")
target_compile_options(bt_hip_p0 PRIVATE ${BT_HIP_NUMERIC_FLAGS})
target_compile_definitions(bt_hip_p0 PUBLIC BT_HIP_ARCH_GFX1103=1)
