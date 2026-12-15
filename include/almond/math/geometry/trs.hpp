#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <expected>
#include <limits>
#include <type_traits>

#include "almond/math/geometry/affine.hpp"

namespace almond::math::geometry
{
	enum class ScaleOrder
	{
		before_rotation,
		after_rotation,
	};

	template <detail::SupportedCoefficient T, typename From, typename To, ScaleOrder Order>
	struct OrderedTransform
	{
		using ScaleFrame = std::conditional_t<Order == ScaleOrder::before_rotation, From, To>;
		Rigid<T, From, To> rigid;
		linalg::Vec3<T, ScaleFrame> factors;
	};

	template <detail::SupportedCoefficient T = float, typename From = void, typename To = From>
	using TRS = OrderedTransform<T, From, To, ScaleOrder::before_rotation>;

	template <detail::SupportedCoefficient T = float, typename From = void, typename To = From>
	using TSR = OrderedTransform<T, From, To, ScaleOrder::after_rotation>;

	template <detail::SupportedCoefficient T, typename From, typename To, ScaleOrder Order>
	[[nodiscard]] constexpr auto to_affine(const OrderedTransform<T, From, To, Order>& value) noexcept
		-> Affine<T, From, To>
	{
		auto result = to_affine(value.rigid);
		constexpr auto dimension = linalg::Vec3<T>::shape_type::size;
		for (std::size_t row = 0; row < dimension; ++row)
		{
			for (std::size_t column = 0; column < dimension; ++column)
			{
				const auto axis = Order == ScaleOrder::before_rotation ? column : row;
				// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
				result.linear(row, column) *= value.factors[axis];
			}
		}
		return result;
	}

	template <detail::SupportedCoefficient T, typename From, typename Middle, typename To, ScaleOrder After,
	          ScaleOrder Before>
	[[nodiscard]] constexpr auto compose(const OrderedTransform<T, Middle, To, After>& after,
	                                     const OrderedTransform<T, From, Middle, Before>& before) noexcept
		-> Affine<T, From, To>
	{
		return compose(to_affine(after), to_affine(before));
	}

	template <detail::SupportedCoefficient T, typename From, typename To, ScaleOrder Order>
	[[nodiscard]] constexpr auto transform_point(const OrderedTransform<T, From, To, Order>& value,
	                                             Point<T, From> point) noexcept -> Point<T, To>
	{
		return transform_point(to_affine(value), point);
	}

	/// shear_tolerance bounds absolute pairwise cosines of normalized columns.
	template <detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto
	try_decompose_trs(const Affine<T, From, To>& value,
	                  std::type_identity_t<T> shear_tolerance = T{64} * std::numeric_limits<T>::epsilon()) noexcept
		-> std::expected<TRS<T, From, To>, NumericError>
	{
		if (!detail::finite(value.linear) || !detail::finite(value.translation.coordinates()) ||
		    !std::isfinite(shear_tolerance))
		{
			return std::unexpected(NumericError::non_finite);
		}
		if (shear_tolerance < T{} || shear_tolerance >= T{1})
		{
			return std::unexpected(NumericError::invalid_argument);
		}
		constexpr auto dimension = linalg::Vec3<T>::shape_type::size;
		std::array<linalg::Vec3<T, To>, dimension> axes;
		std::array<T, dimension> factors{};
		std::size_t largest = 0;
		for (std::size_t column = 0; column < dimension; ++column)
		{
			const auto axis =
				linalg::make_vec<T, To>(value.linear(0, column), value.linear(1, column), value.linear(2, column));
			const auto unit = linalg::try_normalize(axis);
			if (!unit)
			{
				return std::unexpected(NumericError::singular);
			}
			axes.at(column) = *unit;
			factors.at(column) = linalg::length(axis);
			if (!std::isfinite(factors.at(column)))
			{
				return std::unexpected(NumericError::out_of_range);
			}
			if (factors.at(column) > factors.at(largest))
			{
				largest = column;
			}
		}
		auto& right = axes.front();
		auto& up = std::get<1>(axes);
		auto& forward = axes.back();
		const auto cross = linalg::cross(right, up);
		const auto orientation = linalg::dot(cross, forward);
		if (orientation == T{})
		{
			return std::unexpected(NumericError::singular);
		}
		if (std::abs(linalg::dot(right, up)) > shear_tolerance ||
		    std::abs(linalg::dot(right, forward)) > shear_tolerance ||
		    std::abs(linalg::dot(up, forward)) > shear_tolerance)
		{
			return std::unexpected(NumericError::shear);
		}
		if (orientation < T{})
		{
			factors.at(largest) = -factors.at(largest);
			axes.at(largest) = scale(axes.at(largest), T{-1});
		}
		// Re-orthogonalize only after testing the requested shear bound.
		const auto exact_up = linalg::try_normalize(up - scale(right, linalg::dot(right, up)));
		if (!exact_up)
		{
			return std::unexpected(exact_up.error());
		}
		const auto exact_forward = linalg::cross(right, *exact_up);
		linalg::LinearMap<VectorSpace<3, From>, VectorSpace<3, To>, T> orthonormal;
		for (std::size_t row = 0; row < dimension; ++row)
		{
			// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			orthonormal(row, 0) = right[row];
			orthonormal(row, 1) = (*exact_up)[row];
			orthonormal(row, 2) = exact_forward[row];
			// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		}
		const auto rotation = linalg::try_rotation(orthonormal);
		if (!rotation)
		{
			return std::unexpected(rotation.error());
		}
		return TRS<T, From, To>{{*rotation, value.translation},
		                        linalg::make_vec<T, From>(factors.front(), std::get<1>(factors), factors.back())};
	}
} // namespace almond::math::geometry
