#include <algorithm>

#include "almond/math/batch/numeric.hpp"

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#if defined(_MSC_VER) && !defined(__clang__)
// MSVC permits explicit AVX intrinsics without enabling automatic AVX codegen for the whole target.
#pragma warning(disable : 4752)
#define ALMOND_AVX_FUNCTION __declspec(noinline)
#elif defined(__x86_64__) || defined(__i386__)
#define ALMOND_AVX_FUNCTION __attribute__((target("avx"), noinline))
#else
#define ALMOND_AVX_FUNCTION
#endif

namespace almond::math::batch::detail
{
	ALMOND_AVX_FUNCTION void avx_rsqrt(std::span<const float> input, std::span<float> output) noexcept
	{
		std::size_t done = 0;
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
		constexpr std::size_t width = 8;
		const auto smallest = _mm256_set1_ps(std::numeric_limits<float>::min());
		const auto largest = _mm256_set1_ps(std::numeric_limits<float>::max());
		while (input.size() - done >= width)
		{
			const auto from = input.subspan(done, width);
			const auto to = output.subspan(done, width);
			const auto value = _mm256_loadu_ps(from.data());
			const auto normal =
				_mm256_and_ps(_mm256_cmp_ps(value, smallest, _CMP_GE_OQ), _mm256_cmp_ps(value, largest, _CMP_LE_OQ));
			if (_mm256_movemask_ps(normal) == 0xFF)
			{
				_mm256_storeu_ps(to.data(), _mm256_rsqrt_ps(value));
			}
			else
			{
				std::ranges::transform(from, to.begin(), numeric::scalar_detail::native_rsqrt);
			}
			done += width;
		}
		_mm256_zeroupper();
#endif
		std::ranges::transform(input.subspan(done), output.subspan(done).begin(), numeric::scalar_detail::native_rsqrt);
	}
} // namespace almond::math::batch::detail

#undef ALMOND_AVX_FUNCTION
