# =============================================================================
# Blazingtable — HIP (ROCm) kernel library
#
# Standalone-usable and safe under add_subdirectory(src/hip) from the B5 HIP
# engine: it declares three OBJECT libraries — `bt_hip_p0` (31 P0 kernels),
# `bt_hip_core` (22 core pipeline kernels), and `bt_hip_aux` (33 aux/retouch/
# X-Trans/pro_color/SAM3.1/AI kernels) — aggregated by `bt_hip_kernels` (86 total).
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

set(BT_HIP_CORE_SOURCES
  modern_iops_fp32.hip
  layer_dag_fp32.hip
  diff_grading_fp32.hip
  scopes_fp32.hip
)
add_library(bt_hip_core OBJECT ${BT_HIP_CORE_SOURCES})
set_source_files_properties(${BT_HIP_CORE_SOURCES} PROPERTIES LANGUAGE HIP)
set_target_properties(bt_hip_core PROPERTIES
  HIP_ARCHITECTURES "${BT_HIP_ARCH}"
  POSITION_INDEPENDENT_CODE ON)
target_include_directories(bt_hip_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/../gpu")
target_compile_options(bt_hip_core PRIVATE ${BT_HIP_NUMERIC_FLAGS})
target_compile_definitions(bt_hip_core PUBLIC BT_HIP_ARCH_GFX1103=1)

set(BT_HIP_AUX_SOURCES
  ai_fp32_kernels.hip
  pro_color_fp32.hip
  retouch_fp32.hip
  sam31_postprocess_fp32.hip
  xtrans_demosaic.hip
)
add_library(bt_hip_aux OBJECT ${BT_HIP_AUX_SOURCES})
set_source_files_properties(${BT_HIP_AUX_SOURCES} PROPERTIES LANGUAGE HIP)
set_target_properties(bt_hip_aux PROPERTIES
  HIP_ARCHITECTURES "${BT_HIP_ARCH}"
  POSITION_INDEPENDENT_CODE ON)
target_include_directories(bt_hip_aux PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/../gpu")
target_compile_options(bt_hip_aux PRIVATE ${BT_HIP_NUMERIC_FLAGS})
target_compile_definitions(bt_hip_aux PUBLIC BT_HIP_ARCH_GFX1103=1)

add_library(bt_hip_kernels INTERFACE)
target_link_libraries(bt_hip_kernels INTERFACE bt_hip_p0 bt_hip_core bt_hip_aux)
