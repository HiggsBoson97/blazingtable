cmake_minimum_required(VERSION 3.25)
project(blazingtable VERSION 0.9.9 LANGUAGES C CXX)

# Objective-C++ (Metal / CoreML / AppKit bridges) exists on Apple platforms only.
if(APPLE)
  enable_language(OBJCXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(APPLE)
  set(CMAKE_OBJCXX_STANDARD 20)
  set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
endif()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# P28-B1 platform matrix. The default below is the shipping Apple GUI+CLI build, byte for
# byte what every previous release produced; each other variant is one -D flag away:
#   Apple GUI+CLI : (default) BT_COMPUTE_BACKEND=METAL BT_BUILD_GUI=ON
#   Apple CLI     : -DBT_BUILD_GUI=OFF
#   AMD GUI+CLI   : -DBT_COMPUTE_BACKEND=HIP -DBT_DECISION_BACKEND=LOCAL_HIP -DBT_ENABLE_COREML=OFF
#   AMD CLI       : -DBT_COMPUTE_BACKEND=HIP -DBT_DECISION_BACKEND=LOCAL_HIP -DBT_ENABLE_COREML=OFF -DBT_BUILD_GUI=OFF
#   Linux CLI     : -DBT_COMPUTE_BACKEND=CPU -DBT_DECISION_BACKEND=JEV_HTTP -DBT_ENABLE_COREML=OFF -DBT_BUILD_GUI=OFF
set(BT_COMPUTE_BACKEND "METAL" CACHE STRING "Compute backend: METAL | HIP | CPU")
set_property(CACHE BT_COMPUTE_BACKEND PROPERTY STRINGS METAL HIP CPU)
set(BT_DECISION_BACKEND "MLX" CACHE STRING "Decisional backend: MLX | JEV_HTTP | LOCAL_HIP")
set_property(CACHE BT_DECISION_BACKEND PROPERTY STRINGS MLX JEV_HTTP LOCAL_HIP)
option(BT_BUILD_GUI "Build the native SwiftUI + MetalKit app bundle" ON)
option(BT_ENABLE_COREML "Enable the CoreML AI stages (Apple Silicon)" ON)
set(BT_HIP_ARCH "gfx1103" CACHE STRING "AMD HIP target architecture")

set(BT_COMPUTE_BACKENDS METAL HIP CPU)
set(BT_DECISION_BACKENDS MLX JEV_HTTP LOCAL_HIP)
if(NOT BT_COMPUTE_BACKEND IN_LIST BT_COMPUTE_BACKENDS)
  message(FATAL_ERROR "BT_COMPUTE_BACKEND='${BT_COMPUTE_BACKEND}' is invalid; expected one of: METAL HIP CPU")
endif()
if(NOT BT_DECISION_BACKEND IN_LIST BT_DECISION_BACKENDS)
  message(FATAL_ERROR "BT_DECISION_BACKEND='${BT_DECISION_BACKEND}' is invalid; expected one of: MLX JEV_HTTP LOCAL_HIP")
endif()
if(NOT APPLE)
  if(BT_COMPUTE_BACKEND STREQUAL "METAL")
    message(FATAL_ERROR "BT_COMPUTE_BACKEND=METAL requires APPLE; use HIP or CPU")
  endif()
  if(BT_ENABLE_COREML)
    message(FATAL_ERROR "BT_ENABLE_COREML=ON requires APPLE; CoreML has no Linux runtime")
  endif()
endif()

# Native host tuning (opt-in via -DBLAZINGTABLE_NATIVE_CPU=ON for local builds;
# portable default for distributable bottles / release tarballs: Apple Silicon arm64,
# Linux x86-64-v3).
option(BLAZINGTABLE_NATIVE_CPU "Tune for host CPU" OFF)
# No -ffast-math: it rewrites std::isfinite()/isnan() guards to constants and relaxes
# FP reassociation, which would silently delete NaN/Inf validation on the host side.
# All heavy math runs in Metal 4 FP32 kernels, CoreML and Accelerate, so the host TUs
# lose nothing. FP-sensitive TUs additionally pin -fno-fast-math below.
set(COMMON_FLAGS -O3 -fno-fast-math -Wall -Wextra -Wno-unused-parameter -Werror=uninitialized)
if(APPLE)
  # WHY: -fobjc-arc and -mcpu only exist on the Apple toolchain; the Linux branch uses -march.
  list(APPEND COMMON_FLAGS -fobjc-arc)
  if(BLAZINGTABLE_NATIVE_CPU)
    list(APPEND COMMON_FLAGS -mcpu=native)
  else()
    list(APPEND COMMON_FLAGS -mcpu=apple-m1)
  endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  if(BLAZINGTABLE_NATIVE_CPU)
    list(APPEND COMMON_FLAGS -march=native)
  else()
    list(APPEND COMMON_FLAGS -march=x86-64-v3)
  endif()
endif()

# Vendored upstream LibRaw 0.23+ (native Sony A7 V ARW 6.0 / compression 32766)
# Include BEFORE Homebrew headers so vendored <libraw/libraw.h> shadows any older keg.
add_subdirectory(third_party/libraw)
include_directories(BEFORE ${CMAKE_SOURCE_DIR}/third_party/libraw)

if(APPLE)
  execute_process(
    COMMAND brew --prefix
    OUTPUT_VARIABLE HOMEBREW_PREFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  if(NOT HOMEBREW_PREFIX)
    set(HOMEBREW_PREFIX "/opt/homebrew")
  endif()

  # Locate individual keg prefixes (Homebrew builds sandboxed formulas cleanly with these).
  # jpeg-turbo is keg-only, so its lib dir is not under HOMEBREW_PREFIX/lib: swiftc gets it explicitly.
  foreach(_pkg jpeg-turbo)
    execute_process(
      COMMAND brew --prefix ${_pkg}
      OUTPUT_VARIABLE _pkg_prefix
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
    if(_pkg_prefix AND EXISTS "${_pkg_prefix}/include")
      include_directories("${_pkg_prefix}/include")
    endif()
    if(_pkg_prefix AND EXISTS "${_pkg_prefix}/lib")
      link_directories("${_pkg_prefix}/lib")
      set(JPEG_TURBO_KEG_LIB_FLAG "-L${_pkg_prefix}/lib")
    endif()
  endforeach()

  include_directories(
    ${CMAKE_SOURCE_DIR}/src
    ${HOMEBREW_PREFIX}/include
  )
  link_directories(${HOMEBREW_PREFIX}/lib)
else()
  include_directories(${CMAKE_SOURCE_DIR}/src)
  # Linux has no Homebrew prefix, so every third-party library is located by CMake or
  # pkg-config. OpenSSL is the SHA-256 provider of src/platform/platform_compat.cpp.
  find_package(ZLIB REQUIRED)
  find_package(OpenSSL REQUIRED COMPONENTS Crypto)
  find_package(CURL QUIET)
  find_package(PkgConfig QUIET)
  if(PkgConfig_FOUND)
    pkg_check_modules(TURBOJPEG IMPORTED_TARGET libturbojpeg)
    pkg_check_modules(LZ4 IMPORTED_TARGET liblz4)
  endif()
  set(BT_LINUX_LIBS OpenSSL::Crypto ZLIB::ZLIB)
  if(TURBOJPEG_FOUND)
    list(APPEND BT_LINUX_LIBS PkgConfig::TURBOJPEG)
  endif()
  if(LZ4_FOUND)
    list(APPEND BT_LINUX_LIBS PkgConfig::LZ4)
  endif()
  if(CURL_FOUND)
    list(APPEND BT_LINUX_LIBS CURL::libcurl)
  endif()
  message(STATUS "blazingtable Linux link libraries: ${BT_LINUX_LIBS}")
endif()

# Metal 4 compute kernels compile into spatial_kernels.metallib on the Apple METAL backend only;
# the HIP / CPU backends and every Linux build have no metallib at all.
if(APPLE AND BT_COMPUTE_BACKEND STREQUAL "METAL")
# Compile ALL Metal 4 compute kernels (P0 FP32 + AI FP32 + modern IOPs FP32 + X-Trans) into spatial_kernels.metallib
set(METAL_GPU_UNIFORMS_HDR ${CMAKE_SOURCE_DIR}/src/metal/gpu_uniforms.h)
set(METAL_POINTWISE_HDR    ${CMAKE_SOURCE_DIR}/src/metal/pointwise_math.h)
set(METAL_P0_SRC           ${CMAKE_SOURCE_DIR}/src/metal/p0_fp32_kernels.metal)
set(METAL_AI_SRC           ${CMAKE_SOURCE_DIR}/src/metal/ai_fp32_kernels.metal)
set(METAL_MOD_SRC          ${CMAKE_SOURCE_DIR}/src/metal/modern_iops_fp32.metal)
set(METAL_XTRANS_SRC       ${CMAKE_SOURCE_DIR}/src/metal/xtrans_demosaic.metal)
# P18 Track A — non-destructive retouch (heal / clone / PatchMatch remove)
set(METAL_RETOUCH_SRC      ${CMAKE_SOURCE_DIR}/src/metal/retouch_fp32.metal)
# P18 Track B: Programmable Pro Color Engine (curves/colorslice/skinuniformity/halation)
set(METAL_PROCOLOR_SRC     ${CMAKE_SOURCE_DIR}/src/metal/pro_color_fp32.metal)
set(METAL_SCOPES_SRC       ${CMAKE_SOURCE_DIR}/src/metal/scopes_fp32.metal)
# P19 Track B: Unlimited Multi-Instance Compiled Layer DAG
set(METAL_LAYERDAG_SRC     ${CMAKE_SOURCE_DIR}/src/metal/layer_dag_fp32.metal)
# P19 Track C: differentiable FP32 inverse-grading kernels (loss + grad + dE2000)
set(METAL_DIFFGRADE_SRC    ${CMAKE_SOURCE_DIR}/src/metal/diff_grading_fp32.metal)
# P20 Track B2: SAM 3.1 mask postprocess FP32 kernels (decode/union, edge band, JBF, guided, resize/rotate)
set(METAL_SAM31_POST_SRC   ${CMAKE_SOURCE_DIR}/src/metal/sam31_postprocess_fp32.metal)
set(METAL_P0_AIR           ${CMAKE_BINARY_DIR}/p0_fp32_kernels.air)
set(METAL_AI_AIR           ${CMAKE_BINARY_DIR}/ai_fp32_kernels.air)
set(METAL_MOD_AIR          ${CMAKE_BINARY_DIR}/modern_iops_fp32.air)
set(METAL_XTRANS_AIR       ${CMAKE_BINARY_DIR}/xtrans_demosaic.air)
# P18 Track A
set(METAL_RETOUCH_AIR      ${CMAKE_BINARY_DIR}/retouch_fp32.air)
set(METAL_PROCOLOR_AIR     ${CMAKE_BINARY_DIR}/pro_color_fp32.air)
set(METAL_SCOPES_AIR       ${CMAKE_BINARY_DIR}/scopes_fp32.air)
# P19 Track B & C
set(METAL_LAYERDAG_AIR     ${CMAKE_BINARY_DIR}/layer_dag_fp32.air)
set(METAL_DIFFGRADE_AIR    ${CMAKE_BINARY_DIR}/diff_grading_fp32.air)
set(METAL_SAM31_POST_AIR   ${CMAKE_BINARY_DIR}/sam31_postprocess_fp32.air)
set(METAL_LIB              ${CMAKE_BINARY_DIR}/spatial_kernels.metallib)

set(METAL_INC_FLAGS -I ${CMAKE_SOURCE_DIR}/src -I ${CMAKE_SOURCE_DIR}/src/metal)

add_custom_command(
  OUTPUT ${METAL_P0_AIR}
  COMMAND xcrun metal -O3 -std=metal3.2 ${METAL_INC_FLAGS} -c ${METAL_P0_SRC} -o ${METAL_P0_AIR}
  DEPENDS ${METAL_P0_SRC} ${METAL_GPU_UNIFORMS_HDR} ${METAL_POINTWISE_HDR}
  COMMENT "Compiling Metal FP32 P0 kernels (p0_fp32_kernels.metal)"
)

add_custom_command(
  OUTPUT ${METAL_AI_AIR}
  COMMAND xcrun metal -O3 -std=metal3.2 ${METAL_INC_FLAGS} -c ${METAL_AI_SRC} -o ${METAL_AI_AIR}
  DEPENDS ${METAL_AI_SRC} ${METAL_GPU_UNIFORMS_HDR}
  COMMENT "Compiling Metal FP32 AI kernels (ai_fp32_kernels.metal)"
)

add_custom_command(
  OUTPUT ${METAL_MOD_AIR}
  COMMAND xcrun metal -O3 -std=metal3.2 ${METAL_INC_FLAGS} -c ${METAL_MOD_SRC} -o ${METAL_MOD_AIR}
  DEPENDS ${METAL_MOD_SRC} ${METAL_GPU_UNIFORMS_HDR} ${METAL_POINTWISE_HDR}
  COMMENT "Compiling Metal FP32 Modern IOP kernels (modern_iops_fp32.metal)"
)

add_custom_command(
  OUTPUT ${METAL_XTRANS_AIR}
  COMMAND xcrun metal -O3 -std=metal3.2 ${METAL_INC_FLAGS} -c ${METAL_XTRANS_SRC} -o ${METAL_XTRANS_AIR}
  DEPENDS ${METAL_XTRANS_SRC} ${METAL_GPU_UNIFORMS_HDR}
  COMMENT "Compiling Metal FP32 X-Trans demosaic kernel (xtrans_demosaic.metal)"
)

# P18 Track A — retouch FP32 kernels
add_custom_command(
  OUTPUT ${METAL_RETOUCH_AIR}
  COMMAND xcrun metal -O3 -std=metal3.2 ${METAL_INC_FLAGS} -c ${METAL_RETOUCH_SRC} -o ${METAL_RETOUCH_AIR}
  DEPENDS ${METAL_RETOUCH_SRC} ${METAL_GPU_UNIFORMS_HDR} ${METAL_POINTWISE_HDR}
  COMMENT "Compiling Metal FP32 retouch kernels (retouch_fp32.metal)"
)
# P18 Track B: Pro Color Engine FP32 kernels (curves LUT sampling, colorslice,
# skinuniformity, halation/bloom pyramids)
add_custom_command(
  OUTPUT ${METAL_PROCOLOR_AIR}
  COMMAND xcrun metal -O3 -std=metal3.2 ${METAL_INC_FLAGS} -c ${METAL_PROCOLOR_SRC} -o ${METAL_PROCOLOR_AIR}
  DEPENDS ${METAL_PROCOLOR_SRC} ${METAL_GPU_UNIFORMS_HDR} ${METAL_POINTWISE_HDR}
  COMMENT "Compiling Metal FP32 Pro Color kernels (pro_color_fp32.metal)"
)
# P18 Track C — live GPU pro scopes + ICC soft-proof kernels
add_custom_command(
  OUTPUT ${METAL_SCOPES_AIR}
  COMMAND xcrun metal -O3 -std=metal3.2 ${METAL_INC_FLAGS} -c ${METAL_SCOPES_SRC} -o ${METAL_SCOPES_AIR}
  DEPENDS ${METAL_SCOPES_SRC} ${METAL_GPU_UNIFORMS_HDR} ${METAL_POINTWISE_HDR}
  COMMENT "Compiling Metal FP32 pro scopes + soft-proof kernels (scopes_fp32.metal)"
)
# P19 Track B: multi-instance compiled layer DAG FP32 kernel
add_custom_command(
  OUTPUT ${METAL_LAYERDAG_AIR}
  COMMAND xcrun metal -O3 -std=metal3.2 ${METAL_INC_FLAGS} -c ${METAL_LAYERDAG_SRC} -o ${METAL_LAYERDAG_AIR}
  DEPENDS ${METAL_LAYERDAG_SRC} ${METAL_GPU_UNIFORMS_HDR} ${METAL_POINTWISE_HDR}
  COMMENT "Compiling Metal FP32 layer DAG kernels (layer_dag_fp32.metal)"
)

# P19 Track C — differentiable inverse-grading FP32 kernels
add_custom_command(
  OUTPUT ${METAL_DIFFGRADE_AIR}
  COMMAND xcrun metal -O3 -std=metal3.2 ${METAL_INC_FLAGS} -c ${METAL_DIFFGRADE_SRC} -o ${METAL_DIFFGRADE_AIR}
  DEPENDS ${METAL_DIFFGRADE_SRC} ${METAL_GPU_UNIFORMS_HDR} ${METAL_POINTWISE_HDR}
  COMMENT "Compiling Metal FP32 inverse-grading kernels (diff_grading_fp32.metal)"
)

# P20 Track B2 — SAM 3.1 postprocess FP32 kernels
add_custom_command(
  OUTPUT ${METAL_SAM31_POST_AIR}
  COMMAND xcrun metal -O3 -std=metal3.2 ${METAL_INC_FLAGS} -c ${METAL_SAM31_POST_SRC} -o ${METAL_SAM31_POST_AIR}
  DEPENDS ${METAL_SAM31_POST_SRC} ${METAL_GPU_UNIFORMS_HDR} ${METAL_POINTWISE_HDR}
  COMMENT "Compiling Metal FP32 SAM 3.1 postprocess kernels (sam31_postprocess_fp32.metal)"
)

add_custom_command(
  OUTPUT ${METAL_LIB}
  COMMAND xcrun metallib ${METAL_P0_AIR} ${METAL_AI_AIR} ${METAL_MOD_AIR} ${METAL_XTRANS_AIR} ${METAL_RETOUCH_AIR} ${METAL_PROCOLOR_AIR} ${METAL_SCOPES_AIR} ${METAL_LAYERDAG_AIR} ${METAL_DIFFGRADE_AIR} ${METAL_SAM31_POST_AIR} -o ${METAL_LIB}
  DEPENDS ${METAL_P0_AIR} ${METAL_AI_AIR} ${METAL_MOD_AIR} ${METAL_XTRANS_AIR} ${METAL_RETOUCH_AIR} ${METAL_PROCOLOR_AIR} ${METAL_SCOPES_AIR} ${METAL_LAYERDAG_AIR} ${METAL_DIFFGRADE_AIR} ${METAL_SAM31_POST_AIR}
  COMMENT "Linking spatial_kernels.metallib"
)

add_custom_target(metal_shaders ALL DEPENDS ${METAL_LIB})
endif()

# P28-B2: the 5 core I/O + colour/intel TUs are Apple Objective-C++ on macOS and portable
# C++20 everywhere else (vendored static LibRaw + zlib + libjpeg-turbo, zero Apple framework).
if(APPLE)
  set(BT_P28B2_IO_SOURCES
    src/core/raw_loader.mm
    src/core/raster_mask_loader.mm
    src/core/scene_intel.mm
    src/silicon/media_export.mm
    src/silicon/icc_softproof.mm
  )
else()
  set(BT_P28B2_IO_SOURCES
    src/core/raw_loader_linux.cpp
    src/core/raster_mask_loader_linux.cpp
    src/core/scene_intel_linux.cpp
    src/silicon/media_export_linux.cpp
    src/silicon/icc_softproof_linux.cpp
  )
endif()

# Core engine static library
if(APPLE)
  set(BT_PLATFORM_CORE_SOURCES
    src/core/diff_grader.cpp
    src/core/dust_radar.mm
    src/studio/session_host.mm
    src/studio/studio_kernel.mm
    src/studio/studio_json.mm
    src/studio/studio_source.mm
    src/studio/studio_graph.mm
    src/studio/studio_handlers_core.mm
    src/studio/studio_handlers_media.mm
    src/studio/studio_capi.mm
    src/metal/shader_fuser.mm
    src/metal/metal_engine.mm
    # WHY: P20 W2 audit Medium #15 — the 3.6k-line engine monolith is split into cohesive units;
    # WHY: every unit compiles under COMMON_FLAGS (-fno-fast-math) like the rest of the core lib.
    src/metal/metal_engine_helpers.mm
    src/metal/metal_engine_lifecycle.mm
    src/metal/metal_engine_masks.mm
    src/metal/metal_engine_dag.mm
    src/metal/metal_engine_color.mm
    src/metal/metal_engine_retouch.mm
    src/metal/metal_engine_spatial.mm
    src/silicon/ai_residency.mm
    src/silicon/ane_engine.mm
    src/silicon/sam31_tensor_utils.mm
    src/silicon/sam31_cache_codec.mm
    src/silicon/sam31_models.mm
    src/silicon/sam31_mask_engine.mm
    src/silicon/model_manager.mm
    src/silicon/neural_denoise_sr.mm
    # P21 — hs-decide-1-flash MLX Q8 decisional client (resident tools/decide_worker.py helper)
    src/silicon/decisional_engine.mm
    # P28-A — macOS NSURLSession transport for the BYOK Jev POST /v1/decisions backend
    src/silicon/jev_http_backend.mm
    src/bridge/bt_capi.mm
  )
else()
  set(BT_PLATFORM_CORE_SOURCES
    src/core/diff_grader_linux.cpp
    src/core/dust_radar_linux.cpp
    src/studio/session_host_linux.cpp
    src/studio/studio_kernel_linux.cpp
    src/silicon/ai_residency_linux.cpp
    src/silicon/model_manager_linux.cpp
    src/silicon/jev_http_backend_linux.cpp
    src/silicon/stub_coreml_linux.cpp
  )
endif()

add_library(blazingtable_core STATIC
  ${BT_P28B2_IO_SOURCES}
  ${BT_PLATFORM_CORE_SOURCES}
  src/core/camera_profiles.cpp
  src/core/dng_color.cpp
  src/core/module_catalog.cpp            # P20 W2: canonical registry entry point
  src/core/module_catalog_ops.cpp        # P20 W2: canonical OpSpec table + per-op param helpers
  src/core/module_catalog_codec.cpp      # P20 W2: numeric + mask/state serialization and parsing
  src/core/module_catalog_validate.cpp   # P20 W2: type validation + declarative op parsing
  src/core/module_catalog_lower.cpp      # P20 W2: coordinate transforms + edit-spec lowering
  src/core/module_catalog_schema.cpp     # P20 W2: op/mask schema JSON emission
  src/core/layer_dag.cpp    # P19 Track B: unlimited multi-instance compiled layer DAG
  src/core/spline_lut.cpp   # P18 Track B: monotone + periodic spline LUT baker
  src/core/btgrade_codec.cpp
  src/core/json.h
  src/core/lut_loader.cpp
  # P21 — decisional cull policy, crop/style library, portable .xmp subset + sidecar selector
  src/core/cull_policy.cpp
  # P28-A — pluggable decisional backend (local MLX helper | BYOK Jev POST /v1/decisions)
  src/core/decision_backend.cpp
  src/core/decisional_crop_styles.cpp
  src/core/xmp_sidecar.cpp
  src/core/sidecar_mode.cpp
  # P28-B1 — portable platform shims (sha256 / executable path / RSS / RAM / LZ4 / parallel_for)
  src/platform/platform_compat.cpp
  src/studio/grade_graph.cpp
  src/studio/edit_ledger.cpp
  src/studio/studio_store.cpp
  src/studio/btgrade_boundary.cpp
  src/silicon/clip_bpe_tokenizer.cpp
  src/silicon/feature_cache.mm
)
if(NOT APPLE)
  set_source_files_properties(src/silicon/feature_cache.mm PROPERTIES LANGUAGE CXX)
endif()
target_compile_options(blazingtable_core PRIVATE ${COMMON_FLAGS})
# DNG color calibration, built-in camera profiles, the LUT parser and the Ansel/SCUNet/RealPLKSR
# wrappers rely on IEEE-754 NaN/Inf detection (`std::isfinite`) and bit-deterministic FP
# reassociation. COMMON_FLAGS already carries -fno-fast-math; these TUs pin it per file so a
# future flag change cannot strip the guards again.
set_source_files_properties(
  src/core/dng_color.cpp
  src/core/camera_profiles.cpp
  src/core/lut_loader.cpp
  src/core/layer_dag.cpp    # P19 Track B: layer canonical hashing + validation must stay IEEE-754 exact
  src/core/spline_lut.cpp   # P18 Track B: monotone spline tangents must stay IEEE-754 exact
  src/core/diff_grader.cpp  # P19 Track C: finite-diff gradients + bounds must stay IEEE-754 exact
  src/core/cull_policy.cpp  # WHY: composite scoring + noul band routing must stay IEEE-754 exact
  src/core/decision_backend.cpp  # WHY: probability range + finite guards must stay IEEE-754 exact
  src/silicon/jev_http_backend.mm  # WHY: response size and timeout bounds must stay exact
  src/core/decisional_crop_styles.cpp  # WHY: crop geometry + horizon correction must stay IEEE-754 exact
  src/core/xmp_sidecar.cpp  # WHY: every bounded field is finite-checked before serialization
  src/core/sidecar_mode.cpp
  src/silicon/neural_denoise_sr.mm
  src/silicon/icc_softproof.mm
  src/silicon/feature_cache.mm
  # P28-B2 portable Linux I/O + colour/intel TUs: sample -> float mapping, PNG/JPEG sample
  # packing and the DNG colour fold all stay IEEE-754 exact.
  src/core/raw_loader_linux.cpp
  src/core/raster_mask_loader_linux.cpp
  src/core/scene_intel_linux.cpp
  src/silicon/media_export_linux.cpp
  src/silicon/icc_softproof_linux.cpp
  src/core/diff_grader_linux.cpp
  src/core/dust_radar_linux.cpp
  src/studio/session_host_linux.cpp
  src/studio/studio_kernel_linux.cpp
  src/silicon/ai_residency_linux.cpp
  src/silicon/model_manager_linux.cpp
  src/silicon/jev_http_backend_linux.cpp
  src/silicon/stub_coreml_linux.cpp
  PROPERTIES COMPILE_OPTIONS "-fno-fast-math"
)
# P19 Track C: the inverse-grade solver owns Metal dispatch, so this TU is Objective-C++.
if(APPLE)
  set_source_files_properties(src/core/diff_grader.cpp PROPERTIES LANGUAGE OBJCXX)
endif()
# PUBLIC: every target that links the core (CLIs, app, tests) must report the SAME
# version, so the macro travels with the library. The backend matrix travels too, so a
# translation unit can report the variant it was built into without a second header.
target_compile_definitions(blazingtable_core PUBLIC
  BLAZINGTABLE_VERSION="${PROJECT_VERSION}"
  BT_COMPUTE_BACKEND_NAME="${BT_COMPUTE_BACKEND}"
  BT_DECISION_BACKEND_NAME="${BT_DECISION_BACKEND}"
  BT_HIP_ARCH_NAME="${BT_HIP_ARCH}"
  BT_BUILD_GUI_ENABLED=$<BOOL:${BT_BUILD_GUI}>
  BT_COREML_ENABLED=$<BOOL:${BT_ENABLE_COREML}>
)
if(TARGET metal_shaders)
  add_dependencies(blazingtable_core metal_shaders)
endif()

if(NOT APPLE AND BT_COMPUTE_BACKEND STREQUAL "HIP")
  set(CMAKE_HIP_ARCHITECTURES "${BT_HIP_ARCH}")
  enable_language(HIP)
  add_subdirectory(src/hip)
endif()

if(APPLE)
  set(APPLE_FRAMEWORKS
    "-framework Foundation"
    "-framework Metal"
    "-framework MetalPerformanceShaders"
    "-framework MetalKit"
    "-framework CoreGraphics"
    "-framework ImageIO"
    "-framework CoreImage"
    "-framework CoreVideo"
    "-framework CoreML"
    "-framework Vision" # scene_intel.mm offline cull face/eye detection only; never AI masking
    "-framework Accelerate"
    "-framework UniformTypeIdentifiers"
    "-framework QuartzCore"
    "-framework AppKit"
  )

  target_link_libraries(blazingtable_core PUBLIC
    blazingtable_libraw
    turbojpeg
    z
    "-lcompression"
    ${APPLE_FRAMEWORKS}
  )
else()
  target_link_libraries(blazingtable_core PUBLIC
    blazingtable_libraw
    ${BT_LINUX_LIBS}
  )
  if(TARGET bt_hip_engine)
    target_link_libraries(blazingtable_core PUBLIC bt_hip_engine)
    set(BT_CORE_LINK_LIBS
      $<LINK_GROUP:RESCAN,blazingtable_core,bt_hip_engine>
      bt_hip_p0 bt_hip_core bt_hip_aux
    )
  else()
    set(BT_CORE_LINK_LIBS blazingtable_core)
  endif()
endif()
if(APPLE)
  set(BT_CORE_LINK_LIBS blazingtable_core)
endif()

# ONE binary: `blazingtable` dispatches to render / batch / agent / cull / bench /
# models / schema / docs. Every adapter links the same core, so there is no second
# executable to install, ship or keep in sync.
set(BT_CLI_SOURCES
  src/cli/main.mm
  src/cli/render_cli.mm
  src/cli/batch_cli.mm
  src/cli/agent_cli.mm
  src/cli/bench_cli.mm
  src/cli/models_cli.mm
  # P18 Track A — `dust-detect` adapter
  src/cli/dust_cli.mm
  src/cli/cache_cli.mm
  src/cli/match_cli.mm
)
if(NOT APPLE)
  set_source_files_properties(${BT_CLI_SOURCES} PROPERTIES LANGUAGE CXX)
endif()
add_executable(blazingtable ${BT_CLI_SOURCES})
target_compile_options(blazingtable PRIVATE ${COMMON_FLAGS})
target_link_libraries(blazingtable PRIVATE ${BT_CORE_LINK_LIBS})

# Synthetic torture DNG generator (regression fixture for the decode/render gate)
add_executable(gen_torture_dng bench/gen_torture_dng.cpp)
target_compile_options(gen_torture_dng PRIVATE -O3)

if(APPLE)
  add_executable(p1_bridge_probe bench/p1_bridge_probe.mm)
  target_compile_options(p1_bridge_probe PRIVATE ${COMMON_FLAGS})
  target_link_libraries(p1_bridge_probe PRIVATE blazingtable_core)
endif()

# Studio Kernel core proofs (hashes, ledger, store CAS, .btgrade boundary)
add_executable(test_studio_core bench/test_studio_core.cpp)
target_compile_options(test_studio_core PRIVATE ${COMMON_FLAGS})
set_source_files_properties(bench/test_studio_core.cpp PROPERTIES COMPILE_OPTIONS "-fno-fast-math")
target_link_libraries(test_studio_core PRIVATE ${BT_CORE_LINK_LIBS})

# Studio Kernel C ABI probe (proves the header is plain C/C++, and the ABI is a
# thin pass-through to the same kernel `blazingtable agent` uses)
add_executable(test_studio_capi bench/test_studio_capi.cpp)
target_compile_options(test_studio_capi PRIVATE ${COMMON_FLAGS})
target_link_libraries(test_studio_capi PRIVATE ${BT_CORE_LINK_LIBS})

# Live-drawable probe: ViewOptions must never alter a rendered drawable
if(APPLE)
  add_executable(test_studio_drawable bench/test_studio_drawable.mm)
  target_compile_options(test_studio_drawable PRIVATE ${COMMON_FLAGS})
  target_link_libraries(test_studio_drawable PRIVATE blazingtable_core)
endif()

# Native Swift + MetalKit GUI + macOS .app bundle (BT_BUILD_GUI=ON on Apple only:
# -DBT_BUILD_GUI=OFF is the Apple CLI variant, one binary and zero SwiftUI target).
if(BT_BUILD_GUI AND NOT APPLE)
  message(STATUS "BT_BUILD_GUI=ON has no target on this platform yet: the app bundle is the Apple SwiftUI + MetalKit build")
endif()
if(BT_BUILD_GUI AND APPLE AND NOT BT_COMPUTE_BACKEND STREQUAL "METAL")
  message(STATUS "the app bundle is MetalKit, so BT_COMPUTE_BACKEND=${BT_COMPUTE_BACKEND} builds the CLI only")
endif()
if(BT_BUILD_GUI AND APPLE AND BT_COMPUTE_BACKEND STREQUAL "METAL")
set(APP_BIN    ${CMAKE_BINARY_DIR}/blazingtable-app)
set(APP_BUNDLE ${CMAKE_BINARY_DIR}/Blazingtable.app)
set(INFO_PLIST ${CMAKE_BINARY_DIR}/Info.plist)
configure_file(${CMAKE_SOURCE_DIR}/src/app/Info.plist.in ${INFO_PLIST} @ONLY)

# Every SwiftUI source under src/app/ (Canvas, Core incl. StudioKernelClient.swift,
# Prototypes, Theme, main.swift). CONFIGURE_DEPENDS re-globs when files are added.
file(GLOB_RECURSE APP_SWIFT_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/app/*.swift)
list(SORT APP_SWIFT_SOURCES)
set(APP_BRIDGING_HEADER ${CMAKE_SOURCE_DIR}/src/bridge/bt_desktop_bridging.h)

include(ProcessorCount)
ProcessorCount(BT_CPU_COUNT)
if(NOT BT_CPU_COUNT OR BT_CPU_COUNT LESS 2)
  set(BT_SWIFT_THREADS 1)
else()
  math(EXPR BT_SWIFT_THREADS "${BT_CPU_COUNT} - 1")
endif()

set(SWIFT_OBJ_DIR "${CMAKE_BINARY_DIR}/swift_objs")
set(SWIFT_OUTPUT_MAP "${CMAKE_BINARY_DIR}/swift_output_file_map.json")
set(SWIFT_MAP_ENTRIES "")
foreach(_sw_src IN LISTS APP_SWIFT_SOURCES)
  file(RELATIVE_PATH _sw_rel "${CMAKE_SOURCE_DIR}/src/app" "${_sw_src}")
  string(REPLACE "/" "_" _sw_flat "${_sw_rel}")
  string(REGEX REPLACE "\\.swift$" ".o" _sw_obj "${_sw_flat}")
  string(REGEX REPLACE "\\.swift$" ".swiftdeps" _sw_deps "${_sw_flat}")
  string(APPEND SWIFT_MAP_ENTRIES "  \"${_sw_src}\": {\"object\": \"${SWIFT_OBJ_DIR}/${_sw_obj}\", \"swift-dependencies\": \"${SWIFT_OBJ_DIR}/${_sw_deps}\"},\n")
endforeach()
file(WRITE "${SWIFT_OUTPUT_MAP}" "{\n${SWIFT_MAP_ENTRIES}  \"\": {\"swift-dependencies\": \"${SWIFT_OBJ_DIR}/master.swiftdeps\"}\n}\n")

add_custom_command(
  OUTPUT ${APP_BIN} ${APP_BUNDLE}/Contents/MacOS/Blazingtable
  COMMAND ${CMAKE_COMMAND} -E make_directory ${SWIFT_OBJ_DIR}
  COMMAND swiftc -O -swift-version 6 -j ${BT_SWIFT_THREADS} -incremental -output-file-map ${SWIFT_OUTPUT_MAP}
    -I ${CMAKE_SOURCE_DIR}/src
    -import-objc-header ${APP_BRIDGING_HEADER}
    ${APP_SWIFT_SOURCES}
    ${CMAKE_BINARY_DIR}/libblazingtable_core.a
    ${CMAKE_BINARY_DIR}/third_party/libraw/libblazingtable_libraw.a
    -L${HOMEBREW_PREFIX}/lib ${JPEG_TURBO_KEG_LIB_FLAG} -lturbojpeg -lz -lcompression -lc++
    -framework Foundation -framework Metal -framework MetalPerformanceShaders
    -framework MetalKit -framework CoreGraphics -framework ImageIO
    -framework CoreImage -framework CoreVideo -framework CoreML
    -framework Vision # scene_intel.mm offline cull face/eye detection only; never AI masking
    -framework Accelerate -framework UniformTypeIdentifiers
    -framework QuartzCore -framework AppKit -framework SwiftUI
    -o ${APP_BIN}
  COMMAND ${CMAKE_COMMAND} -E make_directory ${APP_BUNDLE}/Contents/MacOS ${APP_BUNDLE}/Contents/Resources
  COMMAND ${CMAKE_COMMAND} -E copy ${APP_BIN} ${APP_BUNDLE}/Contents/MacOS/Blazingtable
  COMMAND ${CMAKE_COMMAND} -E copy ${INFO_PLIST} ${APP_BUNDLE}/Contents/Info.plist
  COMMAND ${CMAKE_COMMAND} -E copy ${METAL_LIB} ${APP_BUNDLE}/Contents/Resources/spatial_kernels.metallib
  DEPENDS blazingtable_core blazingtable_libraw metal_shaders ${APP_SWIFT_SOURCES} ${APP_BRIDGING_HEADER} ${CMAKE_SOURCE_DIR}/src/bridge/bt_capi.h ${CMAKE_SOURCE_DIR}/src/studio/studio_capi.h ${INFO_PLIST} ${SWIFT_OUTPUT_MAP}
  COMMENT "Building native Swift + MetalKit Blazingtable.app bundle"
)
add_custom_target(blazingtable-app-target ALL DEPENDS ${APP_BIN} ${APP_BUNDLE}/Contents/MacOS/Blazingtable)
endif()

# Standard install layout (Homebrew & tarball ready): ONE binary in bin/, the app bundle
# when that variant builds one, the metallib and the model converter script in share/blazingtable.
include(GNUInstallDirs)
install(TARGETS blazingtable
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
set(BT_SHARE_FILES tools/convert_v090_models.py tools/decide_worker.py)
if(TARGET metal_shaders)
  list(INSERT BT_SHARE_FILES 0 ${METAL_LIB})
endif()
install(FILES ${BT_SHARE_FILES}
  DESTINATION ${CMAKE_INSTALL_DATADIR}/blazingtable
)
if(TARGET blazingtable-app-target)
  install(DIRECTORY ${APP_BUNDLE}
    DESTINATION ${CMAKE_INSTALL_DATADIR}/blazingtable
    USE_SOURCE_PERMISSIONS
  )
endif()
