#pragma once

#include <cstddef>

#include "almond/math/core/coefficient_traits.hpp"
#include "almond/math/core/coordinates.hpp"
#include "almond/math/core/element.hpp"
#include "almond/math/core/shape.hpp"
#include "almond/math/core/space.hpp"
#include "almond/math/spaces/dual.hpp"

namespace almond::math::linalg
{
	/// The space of linear maps from From to To.
	template <typename From, typename To>
	requires(CoordinateSpace<From> && CoordinateSpace<To> &&
	         requires { typename Shape<space_traits<To>::dimension, space_traits<From>::dimension>; })
	struct HomSpace {};
} // namespace almond::math::linalg

namespace almond::math
{
	template <typename From, typename To>
	inline constexpr bool enable_coordinates<linalg::HomSpace<From, To>> = true;

	template <typename From, typename To>
	struct space_traits<linalg::HomSpace<From, To>>
	{
		using shape_type = Shape<space_traits<To>::dimension, space_traits<From>::dimension>;
		static constexpr std::size_t dimension = shape_type::size;
	};

	namespace detail
	{
		/// The caller supplies an ordinal below the dimension of the space.
		[[nodiscard]] constexpr auto coordinate(auto& value, std::size_t ordinal) noexcept -> decltype(auto)
		{
			using S = typename std::remove_cvref_t<decltype(value)>::shape_type;
			if constexpr (S::rank == 1)
				return value[ordinal];
			else
				return value.at(*logical_index<S>(ordinal));
		}
	} // namespace detail
} // namespace almond::math

namespace almond::math::linalg
{
	/// A matrix whose columns are the images of the ordered basis vectors of From.
	template <typename From, typename To, detail::ValueCoefficient T>
	using LinearMap = Element<HomSpace<From, To>, T>;

	/// Applies the map to a column vector in its source space.
	template <typename From, typename To, LinearCoefficient T>
	[[nodiscard]] constexpr auto apply(const LinearMap<From, To, T>& map, const Element<From, T>& value) noexcept
		-> Element<To, T>
	{
		Element<To, T> result;
		for (std::size_t row = 0; row < space_traits<To>::dimension; ++row)
		{
			auto coefficient = coefficient_traits<T>::zero();
			for (std::size_t column = 0; column < space_traits<From>::dimension; ++column)
			{
				coefficient = coefficient + map(row, column) * detail::coordinate(value, column);
			}
			detail::coordinate(result, row) = coefficient;
		}
		return result;
	}

	/// Returns the map that applies before, then after.
	template <typename From, typename Intermediate, typename To, LinearCoefficient T>
	[[nodiscard]] constexpr auto compose(const LinearMap<Intermediate, To, T>& after,
	                                     const LinearMap<From, Intermediate, T>& before) noexcept
		-> LinearMap<From, To, T>
	{
		LinearMap<From, To, T> result;
		for (std::size_t column = 0; column < space_traits<From>::dimension; ++column)
		{
			for (std::size_t row = 0; row < space_traits<To>::dimension; ++row)
			{
				auto coefficient = coefficient_traits<T>::zero();
				for (std::size_t index = 0; index < space_traits<Intermediate>::dimension; ++index)
				{
					coefficient = coefficient + after(row, index) * before(index, column);
				}
				result(row, column) = coefficient;
			}
		}
		return result;
	}
} // namespace almond::math::linalg
