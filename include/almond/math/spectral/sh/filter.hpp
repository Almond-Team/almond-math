#pragma once
#include <functional>

#include "almond/math/spectral/sh/basis.hpp"
#include "almond/math/storage/operation_buffers.hpp"

namespace almond::math::sh
{
	enum class Lambert
	{
		irradiance,
		unit_albedo
	};
	/// Convert the m=0 expansion coefficient of a zonal kernel into its convolution multiplier.
	[[nodiscard]] inline auto zonal_multiplier(std::size_t l, double coefficient) noexcept -> double
	{
		return coefficient * std::sqrt(4 * std::numbers::pi / (2 * double(l) + 1));
	}
	[[nodiscard]] inline auto lambert_multiplier(std::size_t l, Lambert response) noexcept -> double
	{
		const double factor = response == Lambert::irradiance ? std::numbers::pi : 1.;
		if (l == 0)
			return factor;
		if (l == 1)
			return factor * (2. / 3);
		if (l % 2)
			return 0;
		// 2 integral_0^1 x P_l(x) dx = -2 P_l(0) / ((l-1)(l+2)), for even l.
		double p = 1;
		for (std::size_t i = 1; i <= l / 2; ++i)
			p *= .5 / double(i) - 1;
		return factor * (-2 * p) / ((double(l) - 1) * (double(l) + 2));
	}
	/// One multiplier per band. Input rows are modes, columns are channels.
	[[nodiscard]] inline auto filter(MatrixView<double> coefficients, std::span<const double> multipliers) noexcept
		-> std::expected<void, NumericError>
	{
		if (multipliers.empty() || size(multipliers.size() - 1) != coefficients.rows() || !coefficients.columns())
			return std::unexpected(NumericError::invalid_argument);
		if (storage::detail::touches(coefficients, {storage::detail::address(multipliers.data()), sizeof(double),
		                                            sizeof(double), multipliers.size()}))
			return std::unexpected(NumericError::invalid_argument);
		for (bool commit : {false, true})
			for (std::size_t l = 0; l < multipliers.size(); ++l)
				for (std::size_t i = l * l; i < (l + 1) * (l + 1); ++i)
					for (std::size_t c = 0; c < coefficients.columns(); ++c)
					{
						const auto value = coefficients(i, c) * multipliers[l];
						if (!std::isfinite(value))
							return std::unexpected(NumericError::non_finite);
						if (commit)
							coefficients(i, c) = value;
					}
		return {};
	}
} // namespace almond::math::sh
