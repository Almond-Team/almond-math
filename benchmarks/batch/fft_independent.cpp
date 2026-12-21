#include "fft_lab.hpp"
namespace fft_lab
{
	void independent(float* re, float* im, const float* cosine, const float* sine, std::size_t n, std::size_t batch)
	{
		for (std::size_t h = 1; h < n; h *= 2)
			for (std::size_t base = 0; base < n; base += h * 2)
				for (std::size_t k = 0; k < h; k++)
				{
					const float c = cosine[h + k], s = sine[h + k];
					auto ar = re + (base + k) * batch, ai = im + (base + k) * batch;
					auto br = ar + h * batch, bi = ai + h * batch;
					for (std::size_t j = 0; j < batch; j++)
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
