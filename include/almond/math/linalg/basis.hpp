#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>

#include "almond/math/linalg/vector_ops.hpp"

namespace almond::math::linalg
{
	template <typename Space, detail::SupportedCoefficient T>
	requires detail::is_vector_space<Space>
	[[nodiscard]] constexpr auto length_squared(const Element<Space, T>& value) noexcept -> T
	{
		return dot(value, value);
	}

	template <typename Space, detail::SupportedCoefficient T>
	requires detail::is_vector_space<Space>
	[[nodiscard]] constexpr auto distance_squared(const Element<Space, T>& a, const Element<Space, T>& b) noexcept -> T
	{
		return length_squared(a - b);
	}

	template <typename Space, detail::SupportedCoefficient T>
	requires detail::is_vector_space<Space>
	[[nodiscard]] auto try_projection(const Element<Space, T>& value, const Element<Space, T>& axis) noexcept
		-> std::expected<Element<Space, T>, NumericError>
	{
		if (!detail::finite(value))
		{
			return std::unexpected(NumericError::non_finite);
		}
		const auto unit = try_normalize(axis);
		if (!unit)
		{
			return std::unexpected(unit.error());
		}
		const auto coefficients = std::span{value.coefficients().data(), space_traits<Space>::dimension};
		const auto magnitude = std::abs(std::ranges::max(coefficients, {},
		                                                 [](T x)
		                                                 {
															 return std::abs(x);
														 }));
		if (magnitude == T{})
		{
			return Element<Space, T>{};
		}
		const auto projected = scale(scale(*unit, dot(value / magnitude, *unit)), magnitude);
		if (!detail::finite(projected))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		return projected;
	}

	template <typename Space, detail::SupportedCoefficient T>
	requires detail::is_vector_space<Space>
	[[nodiscard]] auto try_rejection(const Element<Space, T>& value, const Element<Space, T>& axis) noexcept
		-> std::expected<Element<Space, T>, NumericError>
	{
		const auto parallel = try_projection(value, axis);
		if (!parallel)
		{
			return std::unexpected(parallel.error());
		}
		const auto perpendicular = value - *parallel;
		if (!detail::finite(perpendicular))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		return perpendicular;
	}

	template <detail::SupportedCoefficient T, typename Tag>
	struct OrthonormalBasis3
	{
		Vec3<T, Tag> tangent;
		Vec3<T, Tag> bitangent;
		Vec3<T, Tag> axis;
	};

	/// Selects the least-aligned coordinate axis when the preferred tangent is too close to the given axis.
	template <detail::SupportedCoefficient T, typename Tag>
	[[nodiscard]] auto try_basis(const Vec3<T, Tag>& axis, const Vec3<T, Tag>& preferred = {}) noexcept
		-> std::expected<OrthonormalBasis3<T, Tag>, NumericError>
	{
		const auto normal = try_normalize(axis);
		if (!normal)
		{
			return std::unexpected(normal.error());
		}
		const auto reference = try_normalize(preferred);
		if (!reference && reference.error() != NumericError::zero_length)
		{
			return std::unexpected(reference.error());
		}
		auto cross_product = reference ? cross(*normal, *reference) : Vec3<T, Tag>{};
		if (length(cross_product) <= T{8} * std::numeric_limits<T>::epsilon())
		{
			std::size_t best = 0;
			for (std::size_t i = 1; i < 3; ++i)
			{
				if (std::abs(normal->at({i})) < std::abs(normal->at({best})))
				{
					best = i;
				}
			}
			Vec3<T, Tag> coordinate;
			coordinate.at({best}) = T{1};
			cross_product = cross(*normal, coordinate);
		}
		const auto bitangent = *try_normalize(cross_product);
		return OrthonormalBasis3<T, Tag>{cross(bitangent, *normal), bitangent, *normal};
	}

	/// Measures the oriented angle after projecting both operands onto the plane normal to axis.
	template <detail::SupportedCoefficient T, typename Tag>
	[[nodiscard]] auto try_signed_angle(const Vec3<T, Tag>& first, const Vec3<T, Tag>& second,
	                                    const Vec3<T, Tag>& axis) noexcept -> std::expected<T, NumericError>
	{
		const auto normal = try_normalize(axis);
		const auto a = try_normalize(first);
		const auto b = try_normalize(second);
		if (!normal || !a || !b)
		{
			return std::unexpected(!normal ? normal.error() : (!a ? a.error() : b.error()));
		}
		const auto pa = try_normalize(cross(*normal, *a));
		const auto pb = try_normalize(cross(*normal, *b));
		if (!pa || !pb)
		{
			return std::unexpected(NumericError::zero_length);
		}
		return std::atan2(dot(*normal, cross(*pa, *pb)), dot(*pa, *pb));
	}
} // namespace almond::math::linalg
