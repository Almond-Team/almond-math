#include "almond/math/batch/gaussian_splatting.hpp"
#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace almond::math::batch::gs
{
	auto transform_centers(const geometry::Affine<float, void>& map, std::array<std::span<const float>, 3> input,
	                       std::array<std::span<float>, 3> output, Path path) -> std::expected<Path, Error>
	{
		const auto n = input[0].size();
		for (size_t i = 0; i < 3; i++)
		{
			if (input[i].size() != n || output[i].size() != n)
				return std::unexpected(Error::size_mismatch);
			auto dst = buffers::region(output[i]);
			for (size_t j = 0; j < 3; j++)
			{
				auto src = buffers::region(input[j]);
				if (intersects(dst, src) && (i != j || dst != src))
					return std::unexpected(Error::overlap);
				if (j < i && intersects(dst, buffers::region(output[j])))
					return std::unexpected(Error::overlap);
			}
		}
		const auto m = map.linear;
		const auto t = map.translation.coordinates();
		auto [x, y, z] = input;
		auto [a, b, c] = output;
		size_t i = 0;
		if (path == Path::simd)
		{
#if defined(_M_X64) || defined(__SSE2__)
			for (; i + 4 <= n; i += 4)
			{
				const auto u = _mm_loadu_ps(x.data() + i), v = _mm_loadu_ps(y.data() + i),
						   w = _mm_loadu_ps(z.data() + i);
				auto dot = [&](size_t k)
				{
					auto f = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(m(k, 0)), u), _mm_mul_ps(_mm_set1_ps(m(k, 1)), v));
					return _mm_add_ps(_mm_add_ps(f, _mm_mul_ps(_mm_set1_ps(m(k, 2)), w)), _mm_set1_ps(t[k]));
				};
				_mm_storeu_ps(a.data() + i, dot(0));
				_mm_storeu_ps(b.data() + i, dot(1));
				_mm_storeu_ps(c.data() + i, dot(2));
			}
#else
			path = Path::automatic;
#endif
		}
		auto one = [&](size_t k)
		{
			const float u = x[k], v = y[k], w = z[k];
			a[k] = m(0, 0) * u + m(0, 1) * v + m(0, 2) * w + t[0];
			b[k] = m(1, 0) * u + m(1, 1) * v + m(1, 2) * w + t[1];
			c[k] = m(2, 0) * u + m(2, 1) * v + m(2, 2) * w + t[2];
		};
		if (path == Path::scalar)
		{
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#elif defined(_MSC_VER)
#pragma loop(no_vector)
#elif defined(__GNUC__) && __GNUC__ >= 14
#pragma GCC novector
#endif
			for (; i < n; ++i)
				one(i);
		}
		else
		{
			for (; i < n; ++i)
				one(i);
		}
		return path;
	}
} // namespace almond::math::batch::gs
