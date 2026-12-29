#pragma once

/// Metal-facing uniform layout header.
///
/// WHY: the uniform layouts moved to the portable `src/gpu/gpu_uniforms_portable.h`
/// (zero Apple headers) so Metal shaders and a HIP backend share one byte-identical
/// ABI. This header keeps the historical `metal/gpu_uniforms.h` include path working
/// and adds the Apple host `<simd/simd.h>` include that existing Objective-C++
/// translation units rely on for `simd_float4` / `simd_uint4` literals.

#ifndef __METAL_VERSION__
#include <simd/simd.h>
#endif

#include "../gpu/gpu_uniforms_portable.h"
