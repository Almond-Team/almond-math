#pragma once

#include <limits>

#if defined(_M_X64) || defined(__SSE__) || (defined(_M_IX86_FP) && _M_IX86_FP >= 1)
#include <xmmintrin.h>
#endif

namespace almond::math::numeric::scalar_detail
{
	[[nodiscard]] inline auto normal_rsqrt_input(float value) noexcept -> bool
	{
		return value >= std::numeric_limits<float>::min() && value <= std::numeric_limits<float>::max();
	}

	[[nodiscard]] inline auto compiled_sse_rsqrt() noexcept -> bool
	{
#if defined(_M_X64) || defined(__SSE__) || (defined(_M_IX86_FP) && _M_IX86_FP >= 1)
		return true;
#else
		return false;
#endif
	}

#if defined(_M_X64) || defined(__SSE__) || (defined(_M_IX86_FP) && _M_IX86_FP >= 1)
	[[nodiscard]] inline auto sse_rsqrt(float value) noexcept -> float
	{
		return _mm_cvtss_f32(_mm_rsqrt_ps(_mm_set1_ps(value)));
	}
#endif
} // namespace almond::math::numeric::scalar_detail
