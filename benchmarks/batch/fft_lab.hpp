#pragma once
#include <cstddef>
namespace fft_lab
{
	using Kernel = void(float*, float*, const float*, const float*, std::size_t, std::size_t);
	extern Kernel adjacent, independent, scalar, independent_sse2, independent_avx2;
} // namespace fft_lab
