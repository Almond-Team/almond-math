#pragma once
#include "almond/math/ga/cga3/transform.hpp"
namespace almond::math::ga::cga3
{
	template <typename T, typename F = void>
	using NullCoordinates = linalg::Vec<T, 5, conformal_detail::NullFrame<F>>;

	template <typename T, typename F>
	[[nodiscard]] auto null_coordinates(const ConformalVector<T, F>& x) noexcept
		-> std::expected<NullCoordinates<T, F>, NumericError>
	{
		const auto& c = x.coefficients();
		const auto result = linalg::make_vec<T, conformal_detail::NullFrame<F>>(c[0], c[1], c[2], c[4] - c[3],
		                                                                        std::midpoint(c[3], c[4]));
		if (!almond::math::detail::finite(result))
			return std::unexpected(NumericError::non_finite);
		return result;
	}
	template <typename T, typename F>
	[[nodiscard]] auto orthogonal_coordinates(const NullCoordinates<T, F>& v) noexcept
		-> std::expected<ConformalVector<T, F>, NumericError>
	{
		if (!almond::math::detail::finite(v))
			return std::unexpected(NumericError::non_finite);
		const auto a = v[4] - v[3] / 2, b = v[4] + v[3] / 2;
		if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(b - a))
			return std::unexpected(NumericError::out_of_range);
		if (std::abs((b - a) - v[3]) > 8 * std::numeric_limits<T>::epsilon() * std::abs(v[3]))
			return std::unexpected(NumericError::ill_conditioned);
		return ConformalVector<T, F>{{v[0], v[1], v[2], a, b}};
	}
	template <typename T, typename F>
	[[nodiscard]] auto pairing(const NullCoordinates<T, F>& a, const NullCoordinates<T, F>& b) noexcept -> T
	{
		return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] - a[3] * b[4] - a[4] * b[3];
	}
	template <typename T, typename F>
	[[nodiscard]] auto lift_null(Point<T, F> point, geometry::Point<T, F> origin = {}) noexcept
		-> std::expected<NullCoordinates<T, F>, NumericError>
	{
		const auto v = (point.cartesian() - origin).coordinates();
		const auto q = conformal_detail::half_norm_squared(conformal_detail::wide(v));
		if (!conformal_detail::representable<T>(q))
			return std::unexpected(NumericError::out_of_range);
		return linalg::make_vec<T, conformal_detail::NullFrame<F>>(v[0], v[1], v[2], T{1}, static_cast<T>(q));
	}
	template <typename T, typename F>
	[[nodiscard]] auto try_down(const NullCoordinates<T, F>& v, geometry::Point<T, F> origin = {}) noexcept
		-> std::expected<Point<T, F>, NumericError>
	{
		if (!almond::math::detail::finite(v))
			return std::unexpected(NumericError::non_finite);
		if (v[3] == 0)
		{
			if (v[0] != 0 || v[1] != 0 || v[2] != 0)
				return std::unexpected(NumericError::invalid_argument);
			return std::unexpected(v[4] == 0 ? NumericError::degenerate : NumericError::at_infinity);
		}
		const auto xyz = linalg::make_vec<T, F>(v[0] / v[3], v[1] / v[3], v[2] / v[3]);
		const auto q = conformal_detail::half_norm_squared(conformal_detail::wide(xyz));
		const auto expected = static_cast<double>(v[4]) / v[3];
		if (!std::isfinite(q) || !std::isfinite(expected))
			return std::unexpected(NumericError::out_of_range);
		if (std::abs(q - expected) > 64 * std::numeric_limits<T>::epsilon() * std::max(1., q))
			return std::unexpected(NumericError::invalid_argument);
		return Point<T, F>::make(origin + geometry::Displacement<T, F>{xyz});
	}
} // namespace almond::math::ga::cga3
