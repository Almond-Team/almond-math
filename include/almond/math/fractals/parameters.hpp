#pragma once

#include <string>

#include "almond/math/geometry/rotated_frame.hpp"

namespace almond::math::fractals
{
	enum class Impact
	{
		style,
		projection,
		samples,
		series,
		structure
	};
	enum class Interpolation
	{
		linear,
		logarithmic,
		step
	};
	template <class T>
	requires(std::integral<T> || std::floating_point<T>)
	struct Parameter
	{
		std::string name;
		T initial, minimum, maximum, suggested_min, suggested_max;
		Impact affects;
		Interpolation interpolation = std::integral<T> ? Interpolation::step : Interpolation::linear;
		[[nodiscard]] auto valid(T x) const -> bool
		{
			return !name.empty() && minimum <= suggested_min && suggested_min <= suggested_max &&
			       suggested_max <= maximum && std::isfinite(double(minimum)) && std::isfinite(double(maximum)) &&
			       minimum <= initial && initial <= maximum && x >= minimum && x <= maximum &&
			       (interpolation != Interpolation::logarithmic || minimum > 0) &&
			       (!std::integral<T> || interpolation == Interpolation::step);
		}
		[[nodiscard]] auto edit(T& current, T x, bool prepared = false) const -> std::expected<Impact, NumericError>
		{
			if (!valid(x))
				return std::unexpected(NumericError::invalid_argument);
			if (affects == Impact::structure && current != x && !prepared)
				return std::unexpected(NumericError::unavailable);
			current = x;
			return affects;
		}
		[[nodiscard]] auto mix(T a, T b, double t) const -> std::expected<T, NumericError>
		{
			if (!valid(a) || !valid(b) || !(t >= 0 && t <= 1))
				return std::unexpected(NumericError::invalid_argument);
			if (interpolation == Interpolation::step)
				return t < .5 ? a : b;
			if (t == 0 || t == 1)
				return t == 0 ? a : b;
			if (interpolation == Interpolation::logarithmic)
				return std::clamp(T(std::exp(std::lerp(std::log(double(a)), std::log(double(b)), t))), minimum,
				                  maximum);
			return T(std::lerp(double(a), double(b), t));
		}
	};
	template <class T>
	struct RotationParameter
	{
		std::string name;
		spin::Spin4<T> initial = spin::Spin4<T>::identity();
		Impact affects = Impact::projection;
		geometry::LiftPath lift = geometry::LiftPath::nearest;
		[[nodiscard]] auto mix(const spin::Spin4<T>& a, const spin::Spin4<T>& b, T t) const
			-> std::expected<spin::Spin4<T>, NumericError>
		{
			if (name.empty() || !(t >= 0 && t <= 1))
				return std::unexpected(NumericError::invalid_argument);
			if (t == 0)
				return a;
			if (t == 1)
				return b;
			return geometry::frame_rotation(a, b, t, lift);
		}
	};
} // namespace almond::math::fractals
