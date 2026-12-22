#pragma once

#include <numbers>

#include "almond/math/gs/geometry.hpp"
#include "almond/math/linalg/inverse.hpp"

namespace almond::math::gs
{
	/// Unlike a unit-distance ray, this preserves the original parameterization.
	template <typename T, typename Frame = void>
	struct ParametricRay
	{
		geometry::Point<T, Frame> origin;
		geometry::Direction<T, Frame> direction;
		T minimum{};
		T maximum = std::numeric_limits<T>::infinity();

		[[nodiscard]] auto validate() const -> std::expected<void, NumericError>
		{
			if (!almond::math::detail::finite(origin.coordinates()) ||
			    !almond::math::detail::finite(direction.coordinates()))
				return std::unexpected(NumericError::non_finite);
			if (!(minimum <= maximum) || minimum == std::numeric_limits<T>::infinity() ||
			    maximum == -std::numeric_limits<T>::infinity())
				return std::unexpected(NumericError::invalid_argument);
			if (linalg::length(direction.coordinates()) == 0)
				return std::unexpected(NumericError::zero_length);
			return {};
		}
		[[nodiscard]] auto at(T t) const -> geometry::Point<T, Frame>
		{
			return origin + geometry::Displacement<T, Frame>{scale(direction.coordinates(), t)};
		}
	};

	template <typename T>
	struct RayEvaluation
	{
		T line_parameter{}, parameter{}, peak{}, integral{};
	};

	namespace ray_detail
	{
		/// Integral of exp(-z²/2). Avoid subtracting equal values of erf for same-side tails.
		template <typename T>
		[[nodiscard]] auto gaussian_integral(T a, T b) -> T
		{
			const T width = b - a;
			if (width == 0)
				return T{};
			const T mid = (a + b) / 2;
			if (width * std::max(T{1}, std::abs(mid)) < std::sqrt(std::numeric_limits<T>::epsilon()))
				return width * std::exp(-mid * mid / 2);
			a /= std::numbers::sqrt2_v<T>;
			b /= std::numbers::sqrt2_v<T>;
			const T diff = a >= 0 ? std::erfc(a) - std::erfc(b) :
			               b <= 0 ? std::erfc(-b) - std::erfc(-a) :
			                        std::erf(b) - std::erf(a);
			return std::sqrt(std::numbers::pi_v<T> / 2) * diff;
		}
	} // namespace ray_detail

	/// Unit-peak volume. The integral is with respect to physical arc length.
	template <typename T, typename Frame>
	[[nodiscard]] auto evaluate_ray(const Geometry<T, Frame>& source, const ParametricRay<T, Frame>& ray)
		-> std::expected<RayEvaluation<T>, NumericError>
	{
		const auto valid = ray.validate();
		if (!valid)
			return std::unexpected(valid.error());
		const auto inverse = linalg::try_inverse(source.factor);
		if (!inverse)
			return std::unexpected(inverse.error());
		const auto o = linalg::apply(*inverse, (ray.origin - source.center).coordinates());
		const auto d = linalg::apply(*inverse, ray.direction.coordinates());
		const T speed = linalg::length(d);
		if (!(speed > 0) || !std::isfinite(speed))
			return std::unexpected(NumericError::out_of_range);
		const auto unit = d / speed;
		const T along = linalg::dot(o, unit);
		const auto perpendicular = o - scale(unit, along);
		const T closest = -along / speed;
		if (!std::isfinite(closest))
			return std::unexpected(NumericError::out_of_range);
		const T optimum = std::clamp(closest, ray.minimum, ray.maximum);
		const T minimum_sq = linalg::dot(perpendicular, perpendicular);
		const T delta = optimum == closest ? T{} : std::fma(speed, optimum, along);
		const T peak = std::exp(-(minimum_sq + delta * delta) / 2);
		const T a = std::fma(speed, ray.minimum, along);
		const T b = std::fma(speed, ray.maximum, along);
		const T integral = std::exp(-minimum_sq / 2) * ray_detail::gaussian_integral(a, b) *
		                   (linalg::length(ray.direction.coordinates()) / speed);
		if (!std::isfinite(peak) || !std::isfinite(integral))
			return std::unexpected(NumericError::out_of_range);
		return RayEvaluation<T>{closest, optimum, peak, integral};
	}
} // namespace almond::math::gs
