#include <immintrin.h>

#include "fft_lab.hpp"

namespace fft_lab
{
	namespace
	{
#ifdef ALMOND_FFT_AVX2
		constexpr std::size_t lanes = 8;
		using Packet = __m256;
		inline auto broadcast(float x)
		{
			return _mm256_set1_ps(x);
		}
		inline auto load(const float* x)
		{
			return _mm256_loadu_ps(x);
		}
		inline void store(float* x, Packet p)
		{
			_mm256_storeu_ps(x, p);
		}
		inline auto add(Packet x, Packet y)
		{
			return _mm256_add_ps(x, y);
		}
		inline auto sub(Packet x, Packet y)
		{
			return _mm256_sub_ps(x, y);
		}
		inline auto mul(Packet x, Packet y)
		{
			return _mm256_mul_ps(x, y);
		}
#else
		constexpr std::size_t lanes = 4;
		using Packet = __m128;
		inline auto broadcast(float x)
		{
			return _mm_set1_ps(x);
		}
		inline auto load(const float* x)
		{
			return _mm_loadu_ps(x);
		}
		inline void store(float* x, Packet p)
		{
			_mm_storeu_ps(x, p);
		}
		inline auto add(Packet x, Packet y)
		{
			return _mm_add_ps(x, y);
		}
		inline auto sub(Packet x, Packet y)
		{
			return _mm_sub_ps(x, y);
		}
		inline auto mul(Packet x, Packet y)
		{
			return _mm_mul_ps(x, y);
		}
#endif
	} // namespace
#ifdef ALMOND_FFT_AVX2
	void independent_avx2(
#else
	void independent_sse2(
#endif
		float* re, float* im, const float* cosine, const float* sine, std::size_t n, std::size_t batch)
	{
		for (std::size_t h = 1; h < n; h *= 2)
			for (std::size_t base = 0; base < n; base += h * 2)
				for (std::size_t k = 0; k < h; k++)
				{
					const float c = cosine[h + k], s = sine[h + k];
					auto ar = re + (base + k) * batch, ai = im + (base + k) * batch;
					auto br = ar + h * batch, bi = ai + h * batch;
					std::size_t j = 0;
					for (; j + lanes <= batch; j += lanes)
					{
						auto x = load(br + j), y = load(bi + j);
						auto r = sub(mul(x, broadcast(c)), mul(y, broadcast(s)));
						auto t = add(mul(x, broadcast(s)), mul(y, broadcast(c)));
						auto a = load(ar + j), b = load(ai + j);
						store(br + j, sub(a, r));
						store(bi + j, sub(b, t));
						store(ar + j, add(a, r));
						store(ai + j, add(b, t));
					}
					for (; j < batch; ++j)
					{
						const float r = br[j] * c - bi[j] * s, t = br[j] * s + bi[j] * c;
						const float a = ar[j], b = ai[j];
						br[j] = a - r;
						bi[j] = b - t;
						ar[j] = a + r;
						ai[j] = b + t;
					}
				}
	}
} // namespace fft_lab
