#pragma once

#include <cfenv>
#if defined(_M_X64) || defined(__SSE2__)
#include <xmmintrin.h>
#endif

namespace almond::math::fp
{
	/// The checked path is qualified for masked SSE exceptions, gradual underflow and round-to-nearest.
	[[nodiscard]] inline auto supported() noexcept -> bool
	{
#if (defined(_M_X64) || defined(__SSE2__)) && !defined(__FAST_MATH__) && !defined(_M_FP_FAST)
		constexpr unsigned modes = (1u << 6) | (3u << 13) | (1u << 15);
		constexpr unsigned masks = 63u << 7;
		return (_mm_getcsr() & (modes | masks)) == masks && std::fegetround() == FE_TONEAREST;
#else
		return false;
#endif
	}
} // namespace almond::math::fp
