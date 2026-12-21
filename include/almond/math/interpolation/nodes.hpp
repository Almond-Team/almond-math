#pragma once
#include <algorithm>
#include <cmath>
#include <expected>
#include <span>
#include <vector>

#include "almond/math/core/coefficient_traits.hpp"
#include "almond/math/core/numeric_error.hpp"

namespace almond::math::interpolation
{
	template <class T>
	using Result = std::expected<T, NumericError>;
	enum class Side
	{
		unique,
		left,
		right
	};
	enum class Boundary
	{
		reject,
		extrapolate,
		clamp,
		periodic,
		reflect,
		clamp_indices
	};

	template <typename T>
	struct Segment
	{
		std::size_t index;
		T t, extent, orientation;
	};
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto validate_axis(std::span<const T> x) -> Result<void>
	{
		if (x.size() < 2)
			return std::unexpected(NumericError::invalid_argument);
		for (std::size_t i = 0; i < x.size(); ++i)
		{
			if (!std::isfinite(x[i]))
				return std::unexpected(NumericError::non_finite);
			if (i && x[i] <= x[i - 1])
				return std::unexpected(NumericError::degenerate);
		}
		if (!std::isfinite(x.back() - x.front()))
			return std::unexpected(NumericError::out_of_range);
		return {};
	}

	namespace nodal
	{
		// The owner or grid preparation validates the axis once.
		template <detail::SupportedCoefficient T>
		auto locate(std::span<const T> x, T u, Boundary boundary, Side side) -> Result<Segment<T>>
		{
			if (!std::isfinite(u))
				return std::unexpected(NumericError::non_finite);
			const auto a = x.front(), b = x.back(), length = b - a;
			T orientation = 1;
			const bool outward = (u == a && side == Side::left) || (u == b && side == Side::right);
			if (u < a || u > b || outward)
			{
				switch (boundary)
				{
					case Boundary::reject:
						return std::unexpected(NumericError::out_of_range);
					case Boundary::clamp:
					case Boundary::clamp_indices:
						u = std::clamp(u, a, b);
						orientation = 0;
						break;
					case Boundary::extrapolate:
						break;
					case Boundary::periodic:
					case Boundary::reflect:
						{
							bool mirror = boundary == Boundary::reflect;
							const auto period = mirror ? 2 * length : length;
							if (!std::isfinite(period) || !std::isfinite(u - a))
								return std::unexpected(NumericError::out_of_range);
							auto r = std::fmod(u - a, period);
							if (r < 0)
								r += period;
							if (mirror &&
							    (r > length || (r == length && side == Side::right) || (r == 0 && side == Side::left)))
							{
								if (r > length)
									r = period - r;
								orientation = -1;
								side = side == Side::right ? Side::left : Side::right;
							}
							else if (!mirror && r == 0 && side == Side::left)
								r = length;
							u = std::clamp(a + r, a, b);
							break;
						}
				}
			}
			const auto found =
				side == Side::left ? std::lower_bound(x.begin(), x.end(), u) : std::upper_bound(x.begin(), x.end(), u);
			const auto i = std::clamp(std::size_t(found - x.begin()), std::size_t{1}, x.size() - 1) - 1;
			const auto extent = x[i + 1] - x[i], t = (u - x[i]) / extent;
			if (!std::isfinite(t))
				return std::unexpected(NumericError::out_of_range);
			return Segment<T>{i, t, extent, orientation};
		}
	} // namespace nodal

	template <detail::SupportedCoefficient T>
	class Samples
	{
		std::vector<T> knots_, values_;
		Samples(std::span<const T> x, std::span<const T> y) : knots_(x.begin(), x.end()), values_(y.begin(), y.end()) {}

	public:
		[[nodiscard]] static auto make(std::span<const T> x, std::span<const T> y) -> Result<Samples>
		{
			if (x.size() != y.size())
				return std::unexpected(NumericError::invalid_argument);
			if (auto valid = validate_axis(x); !valid)
				return std::unexpected(valid.error());
			for (T v : y)
				if (!std::isfinite(v))
					return std::unexpected(NumericError::non_finite);
			return Samples{x, y};
		}
		[[nodiscard]] auto knots() const& -> std::span<const T>
		{
			return knots_;
		}
		[[nodiscard]] auto values() const& -> std::span<const T>
		{
			return values_;
		}
		auto knots() const&& = delete;
		auto values() const&& = delete;
		[[nodiscard]] auto locate(T u, Boundary b = Boundary::reject, Side side = Side::unique) const
		{
			return nodal::locate<T>(knots_, u, b, side);
		}
		[[nodiscard]] auto linear(T u, Boundary b = Boundary::reject) const -> Result<T>
		{
			const auto s = locate(u, b);
			if (!s)
				return std::unexpected(s.error());
			const T result = std::lerp(values_[s->index], values_[s->index + 1], s->t);
			if (!std::isfinite(result))
				return std::unexpected(NumericError::out_of_range);
			return result;
		}
		[[nodiscard]] auto slope(T u, Side side = Side::unique, Boundary b = Boundary::reject) const -> Result<T>
		{
			const auto s = locate(u, b, side);
			if (!s)
				return std::unexpected(s.error());
			const auto difference = [&](auto& segment)
			{
				return segment.orientation * (values_[segment.index + 1] - values_[segment.index]) / segment.extent;
			};
			const auto value = difference(*s);
			if (side == Side::unique)
			{
				const auto left = locate(u, b, Side::left), right = locate(u, b, Side::right);
				if (left && right && difference(*left) != difference(*right))
					return std::unexpected(NumericError::degenerate);
			}
			if (!std::isfinite(value))
				return std::unexpected(NumericError::out_of_range);
			return value;
		}
	};
} // namespace almond::math::interpolation
