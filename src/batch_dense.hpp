#pragma once
#include "almond/math/batch/detail/kernel.hpp"

namespace almond::math::batch::detail
{
	// The caller checks all six unit strides and the writable regions. Inputs may coincide.
	template <class T>
	void dense(const ReadBuffer<T>& input, const WriteBuffer<T>& output, const AffineCoefficients<T>& map) noexcept
	{
		const auto [sx, sy, sz] = input.channels;
		const auto [dx, dy, dz] = output.channels;
		const auto n = input.size;
		const auto [a, b, c, d, e, f, g, h, j] = map.linear;
		const auto [tx, ty, tz] = map.translation;
		for (std::size_t i = 0; i < n; ++i)
		{
			const auto x = sx[i], y = sy[i], z = sz[i];
			dx[i] = a * x + d * y + g * z + tx;
			dy[i] = b * x + e * y + h * z + ty;
			dz[i] = c * x + f * y + j * z + tz;
		}
	}
} // namespace almond::math::batch::detail
