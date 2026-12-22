#pragma once

#include <limits>

#include "almond/math/calculus/difference.hpp"
#include "almond/math/fractals/spatial.hpp"
#include "almond/math/geometry/roles.hpp"

namespace almond::math::fractals
{
	enum class Guarantee
	{
		signed_distance,
		lower_bound,
		heuristic
	};
	template <class T>
	struct Distance
	{
		T value;
		Guarantee kind = Guarantee::heuristic;
		[[nodiscard]] auto valid() const noexcept -> bool
		{
			return std::isfinite(value) && (kind != Guarantee::lower_bound || value >= 0);
		}
	};
	template <class T>
	using FieldValue = std::expected<Distance<T>, NumericError>;

	template <class T>
	struct SphereField
	{
		T radius = 1;
		linalg::Vec3<T> center{};
		[[nodiscard]] auto operator()(linalg::Vec3<T> x) const -> FieldValue<T>
		{
			if (!(radius > 0) || !std::isfinite(radius))
				return std::unexpected(NumericError::invalid_argument);
			const auto v = x - center;
			T distance = std::hypot(v[0], v[1], v[2]) - radius;
			if (!std::isfinite(distance))
				return std::unexpected(NumericError::non_finite);
			return Distance<T>{distance, Guarantee::signed_distance};
		}
	};
	template <class T>
	struct SpatialField
	{
		SpatialMap<T> map;
		unsigned limit = 12;
		T bailout = 8;
		[[nodiscard]] auto operator()(linalg::Vec3<T> x) const -> FieldValue<T>
		{
			auto result = map.probe(x, limit, bailout);
			if (!result)
				return std::unexpected(result.error());
			return Distance<T>{result->estimate, Guarantee::heuristic};
		}
	};
	template <class A, class B>
	[[nodiscard]] auto field_min(A left, B right)
	{
		return [left, right]<class T>(linalg::Vec3<T> x) -> FieldValue<T>
		{
			auto a = left(x), b = right(x);
			if (!a || !b)
				return std::unexpected(!a ? a.error() : b.error());
			if (!a->valid() || !b->valid())
				return std::unexpected(NumericError::invalid_argument);
			const bool lower = a->kind == Guarantee::lower_bound && b->kind == Guarantee::lower_bound;
			return Distance<T>{std::min(a->value, b->value), lower ? Guarantee::lower_bound : Guarantee::heuristic};
		};
	}

	template <class T>
	struct FieldDifferential
	{
		Distance<T> sample;
		std::expected<linalg::Vec3<T>, NumericError> gradient = std::unexpected(NumericError::unavailable);
		[[nodiscard]] auto normal() const -> std::expected<geometry::Normal<T>, NumericError>
		{
			if (!gradient)
				return std::unexpected(gradient.error());
			const auto n = linalg::try_normalize(*gradient);
			if (!n)
				return std::unexpected(n.error());
			return geometry::Normal<T>{*n};
		}
		[[nodiscard]] auto directional(geometry::Direction<T> direction) const -> std::expected<T, NumericError>
		{
			if (!gradient)
				return std::unexpected(gradient.error());
			auto d = linalg::dot(*gradient, direction.coordinates());
			if (!std::isfinite(d))
				return std::unexpected(NumericError::out_of_range);
			return d;
		}
	};

	template <class Field, class T>
	[[nodiscard]] auto differential(const Field& f, linalg::Vec3<T> x, T h)
		-> std::expected<FieldDifferential<T>, NumericError>
	{
		auto value = f(x);
		if (!value)
			return std::unexpected(value.error());
		if (!value->valid())
			return std::unexpected(NumericError::invalid_argument);
		FieldDifferential<T> result{*value};
		if constexpr (std::same_as<Field, SphereField<T>>)
			result.gradient = linalg::try_normalize(x - f.center);
		else
		{
			linalg::Vec3<T> g{};
			for (unsigned k = 0; k < 3; ++k)
			{
				linalg::Vec3<T> axis{};
				axis[k] = 1;
				auto slope = calculus::directional_difference(
					[&](auto p)
					{
						auto v = f(p);
						return v && v->valid() ? v->value : std::numeric_limits<T>::quiet_NaN();
					},
					x, axis, h);
				if (!slope)
					return result;
				g[k] = *slope;
			}
			result.gradient = g;
		}
		return result;
	}
} // namespace almond::math::fractals
