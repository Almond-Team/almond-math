#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace almond::math::tests::cases
{
	enum class Rule
	{
		bits,
		category,
		numeric,
		relative,
		ulp,
		angle,
		residual,
		statistic
	};
	struct Case
	{
		std::string id, domain;
		Rule rule = Rule::numeric;
		double absolute = 2e-6, relative = 2e-5;

		[[nodiscard]] auto accepts(double value, double reference) const -> bool
		{
			if (std::isnan(reference))
				return std::isnan(value);
			if (!std::isfinite(reference) || !std::isfinite(value))
				return value == reference;
			switch (rule)
			{
				case Rule::bits:
				case Rule::category:
					return value == reference;
				case Rule::relative:
					return std::abs(value - reference) <= relative * std::abs(reference);
				case Rule::angle:
				case Rule::residual:
				case Rule::statistic:
					return std::abs(value - reference) <= absolute;
				case Rule::ulp:
					{
						auto ordered = [](float f)
						{
							auto w = std::bit_cast<std::uint32_t>(f);
							return w & 0x80000000u ? ~w : (w | 0x80000000u);
						};
						return std::abs(static_cast<double>(ordered(static_cast<float>(value))) -
						                ordered(static_cast<float>(reference))) <= absolute;
					}
				case Rule::numeric:
					return std::abs(value - reference) <=
					       absolute + relative * std::max(std::abs(value), std::abs(reference));
			}
			return false;
		}
		[[nodiscard]] auto passes(double cpu, double gpu, double reference) const -> bool
		{
			return accepts(cpu, reference) && accepts(gpu, reference);
		}
	};
	using Direction = std::array<double, 3>;
	inline auto angle(Direction a, Direction b) -> double
	{
		const auto cross = std::hypot(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]);
		const auto dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
		if (!std::isfinite(cross) || !std::isfinite(dot) || (cross == 0 && dot == 0))
			return std::numeric_limits<double>::quiet_NaN();
		return std::atan2(cross, dot);
	}
	inline constexpr std::array<float, 12> matrices{1, 4, 2, 5, 3, 6, -1, 0, 2, 0, 0, 3};
	inline constexpr std::array<float, 16> images{1, 4, 2, 5, 3, 6, 50, 122, -1, 0, 2, 0, 0, 3, 9, 27};
} // namespace almond::math::tests::cases
