#include "fft_lab.hpp"
namespace fft_lab
{
	void scalar(float* re, float* im, const float* cosine, const float* sine, std::size_t n, std::size_t batch)
	{
		for (std::size_t h = 1; h < n; h *= 2)
			for (std::size_t base = 0; base < n * batch; base += h * 2)
			{
				auto ar = re + base, ai = im + base;
				auto br = ar + h, bi = ai + h;
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
				for (std::size_t j = 0; j < h; j++)
				{
					const float c = cosine[h + j], s = sine[h + j];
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
