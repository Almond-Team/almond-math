#pragma once

#include <algorithm>
#include <cmath>
#include <expected>
#include <type_traits>

#include "almond/math/geometry/affine.hpp"

namespace almond::math::geometry
{
	template <detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto rigid_about(Point<T, Frame> pivot, const linalg::UnitQuat<T, Frame>& rotation) noexcept
		-> std::expected<Rigid<T, Frame, Frame>, NumericError>
	{
		const auto& origin = pivot.coordinates();
		if (!detail::finite(origin))
		{
			return std::unexpected(NumericError::non_finite);
		}
		const auto offset = origin - linalg::rotate(rotation, origin);
		if (!detail::finite(offset))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		return Rigid<T, Frame, Frame>{rotation, Displacement<T, Frame>{offset}};
	}

	/// Uniform Catmull–Rom between start and end, with coincident control points allowed.
	template <detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto catmull_rom(Point<T, Frame> previous, Point<T, Frame> start, Point<T, Frame> end,
	                               Point<T, Frame> next, std::type_identity_t<T> parameter) noexcept
		-> std::expected<Point<T, Frame>, NumericError>
	{
		if (!detail::finite(previous.coordinates()) || !detail::finite(start.coordinates()) ||
		    !detail::finite(end.coordinates()) || !detail::finite(next.coordinates()) || !std::isfinite(parameter))
		{
			return std::unexpected(NumericError::non_finite);
		}
		if (parameter < T{} || parameter > T{1})
		{
			return std::unexpected(NumericError::invalid_argument);
		}
		if (parameter == T{} || parameter == T{1})
		{
			return parameter == T{} ? start : end;
		}
		const auto one_minus = T{1} - parameter;
		const auto blend = (parameter * parameter) * (T{3} - T{2} * parameter);
		const auto left_tangent = (T{0.5} * parameter) * (one_minus * one_minus);
		const auto right_tangent = (T{-0.5} * parameter) * (parameter * one_minus);
		const auto result = linalg::mix(start.coordinates(), end.coordinates(), blend) +
		                    scale((end - previous).coordinates(), left_tangent) +
		                    scale((next - start).coordinates(), right_tangent);
		if (!detail::finite(result))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		return Point<T, Frame>{result};
	}

	/// Monotone cubic segment using harmonic slopes of uniform neighboring keys.
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto monotone_cubic(T previous, T start, T end, T next, std::type_identity_t<T> parameter) noexcept
		-> std::expected<T, NumericError>
	{
		if (!std::isfinite(previous) || !std::isfinite(start) || !std::isfinite(end) || !std::isfinite(next) ||
		    !std::isfinite(parameter))
		{
			return std::unexpected(NumericError::non_finite);
		}
		if (parameter < T{} || parameter > T{1})
		{
			return std::unexpected(NumericError::invalid_argument);
		}
		if (parameter == T{} || parameter == T{1} || start == end)
		{
			return parameter == T{1} ? end : start;
		}
		const auto delta = end - start;
		const auto before = start - previous;
		const auto after = next - end;
		if (!std::isfinite(delta) || !std::isfinite(before) || !std::isfinite(after))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		const auto slope_ratio = [](T adjacent, T current)
		{
			if (adjacent == T{} || std::signbit(adjacent) != std::signbit(current))
			{
				return T{};
			}
			const auto ratio = std::abs(adjacent / current);
			return ratio < T{1} ? (T{2} * ratio) / (T{1} + ratio) : T{2} / (T{1} + (T{1} / ratio));
		};
		const auto t = parameter;
		const auto u = T{1} - t;
		const auto weight = (t * t) * (T{3} - T{2} * t) + (t * (u * u)) * slope_ratio(before, delta) -
		                    ((t * t) * u) * slope_ratio(after, delta);
		return std::lerp(start, end, std::clamp(weight, T{}, T{1}));
	}
} // namespace almond::math::geometry
