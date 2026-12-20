#pragma once
#include "almond/math/lie/update.hpp"
namespace almond::math::lie
{
	template <typename F, typename T, typename A, typename B>
	[[nodiscard]] auto interpolate(const Group<F, T, A, B>& a, const Group<F, T, A, B>& b,
	                               std::type_identity_t<T> t) noexcept -> std::expected<Group<F, T, A, B>, NumericError>
	{
		if (!(t >= 0 && t <= 1))
			return std::unexpected(NumericError::invalid_argument);
		if (t == 0)
			return a;
		if (t == 1)
			return b;
		const auto relative = minus<Side::right>(b, a);
		if (!relative)
			return std::unexpected(relative.error());
		return plus<Side::right>(a, *relative * t);
	}
	template <typename F, typename T, typename A, typename B>
	[[nodiscard]] auto cubic(std::array<Group<F, T, A, B>, 4> control, std::type_identity_t<T> t) noexcept
		-> std::expected<Group<F, T, A, B>, NumericError>
	{
		if (t == 0)
			return control.front();
		if (t == 1)
			return control.back();
		for (std::size_t end = 3; end > 0; --end)
			for (std::size_t j = 0; j < end; ++j)
			{
				auto g = interpolate(control.at(j), control.at(j + 1), t);
				if (!g)
					return std::unexpected(g.error());
				control.at(j) = *g;
			}
		return control.front();
	}
} // namespace almond::math::lie
