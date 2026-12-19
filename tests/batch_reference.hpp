#pragma once
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>

namespace almond::math::tests::reference
{
	using Rows = std::array<std::array<double, 4>, 3>;
	using Triple = std::array<double, 3>;
	inline constexpr Rows matrix{{{-2, 0.5, 0.25, 3}, {1, 3, -0.5, -1}, {0.5, -1, 2, 2}}};
	inline constexpr auto point(std::size_t i) -> Triple
	{
		return {static_cast<double>(i % 37) / 8 - 2, static_cast<double>((i * 7) % 29) / 4 - 3,
		        static_cast<double>((i * 3) % 41) / 8 - 1};
	}
	// Independent row-based FP64 oracle. Kept outside the timed implementation.
	auto affine(const Rows& rows, const Triple& p) noexcept -> Triple;
	template <class T>
	auto matches(const Triple& expected, const auto& actual) -> bool
	{
		for (std::size_t k = 0; k < 3; ++k)
		{
			const double a = actual[k], e = expected.at(k);
			if (!std::isfinite(a) || std::abs(a - e) > 64 * std::numeric_limits<T>::epsilon() * (1 + std::abs(e)))
				return false;
		}
		return true;
	}
} // namespace almond::math::tests::reference
