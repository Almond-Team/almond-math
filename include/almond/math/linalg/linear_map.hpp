#pragma once

#include <cstddef>

#include "almond/math/core/coefficient_traits.hpp"
#include "almond/math/core/element.hpp"
#include "almond/math/core/shape.hpp"
#include "almond/math/core/space.hpp"

namespace almond::math::linalg
{
	/// The space of linear maps from From to To.
	template <typename From, typename To>
	requires(detail::is_vector_space<From> && detail::is_vector_space<To> &&
	         requires { typename Shape<space_traits<To>::dimension, space_traits<From>::dimension>; })
	struct HomSpace {};
} // namespace almond::math::linalg

namespace almond::math
{
	template <typename From, typename To>
	struct space_traits<linalg::HomSpace<From, To>>
	{
		using shape_type = Shape<space_traits<To>::dimension, space_traits<From>::dimension>;
		static constexpr std::size_t dimension = shape_type::size;
	};
} // namespace almond::math

namespace almond::math::linalg
{
	/// A matrix whose columns are the images of the ordered basis vectors of From.
	template <typename From, typename To, detail::SupportedCoefficient T>
	using LinearMap = Element<HomSpace<From, To>, T>;

	/// Applies the map to a column vector in its source space.
	template <typename From, typename To, detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto apply(const LinearMap<From, To, T>& map, const Element<From, T>& value) noexcept
		-> Element<To, T>
	{
		Element<To, T> result;
		for (std::size_t row = 0; row < space_traits<To>::dimension; ++row)
		{
			auto coefficient = coefficient_traits<T>::zero();
			for (std::size_t column = 0; column < space_traits<From>::dimension; ++column)
			{
				// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
				coefficient += map(row, column) * value[column];
			}
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			result[row] = coefficient;
		}
		return result;
	}

	/// Returns the map that applies before, then after.
	template <typename From, typename Intermediate, typename To, detail::SupportedCoefficient T>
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
					coefficient += after(row, index) * before(index, column);
				}
				result(row, column) = coefficient;
			}
		}
		return result;
	}
} // namespace almond::math::linalg
