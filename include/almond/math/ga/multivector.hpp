#pragma once

#include <concepts>
#include <cstddef>

#include "almond/math/core/coefficient_traits.hpp"
#include "almond/math/core/element.hpp"
#include "almond/math/ga/clifford_space.hpp"

namespace almond::math::ga
{
	namespace detail
	{
		template <typename T>
		concept CliffordCoefficient = CommutativeCoefficient<T> && LinearCoefficient<T> && NegatableCoefficient<T>;

		template <typename Algebra>
		concept CliffordAlgebra = requires {
			typename algebra_traits<Algebra>::base_space;
			typename algebra_traits<Algebra>::metric_type;
			{
				algebra_traits<Algebra>::vector_mask(0)
			} -> std::same_as<std::size_t>;
			{
				algebra_traits<Algebra>::blade_grade(0)
			} -> std::same_as<std::size_t>;
			requires algebra_traits<Algebra>::vector_dimension == algebra_traits<Algebra>::metric_type::entries.size();
			requires algebra_traits<Algebra>::blade_count == space_traits<Algebra>::dimension;
		};
	} // namespace detail

	/// An owning dense value indexed by basis blade masks.
	template <detail::CliffordAlgebra Algebra, detail::CliffordCoefficient T>
	using Multivector = Element<Algebra, T>;

	/// Copies a vector into the grade-one slots of the selected algebra.
	template <detail::CliffordAlgebra Algebra, almond::math::detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto
	embed_vector(const Element<typename algebra_traits<Algebra>::base_space, T>& value) noexcept
		-> Multivector<Algebra, T>
	{
		using Traits = algebra_traits<Algebra>;
		Multivector<Algebra, T> result;
		for (std::size_t axis = 0; axis < Traits::vector_dimension; ++axis)
		{
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			result[Traits::vector_mask(axis)] = value[axis];
		}
		return result;
	}

	/// Extracts the grade-one coefficients as a vector in the original space.
	template <detail::CliffordAlgebra Algebra, almond::math::detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto vector_part(const Multivector<Algebra, T>& value) noexcept
		-> Element<typename algebra_traits<Algebra>::base_space, T>
	{
		using Traits = algebra_traits<Algebra>;
		Element<typename Traits::base_space, T> result;
		for (std::size_t axis = 0; axis < Traits::vector_dimension; ++axis)
		{
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			result[axis] = value[Traits::vector_mask(axis)];
		}
		return result;
	}

	/// Projects onto blades of degree K in the same algebra.
	template <std::size_t K, detail::CliffordAlgebra Algebra, almond::math::detail::SupportedCoefficient T>
	requires(K <= algebra_traits<Algebra>::vector_dimension)
	[[nodiscard]] constexpr auto grade(const Multivector<Algebra, T>& value) noexcept -> Multivector<Algebra, T>
	{
		using Traits = algebra_traits<Algebra>;
		Multivector<Algebra, T> result;
		for (std::size_t mask = 0; mask < Traits::blade_count; ++mask)
		{
			if (Traits::blade_grade(mask) == K)
			{
				// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
				result[mask] = value[mask];
			}
		}
		return result;
	}

	/// Returns the metric scalar product and the exterior product of two vectors.
	template <detail::CliffordAlgebra Algebra, almond::math::detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto
	geometric_product(const Element<typename algebra_traits<Algebra>::base_space, T>& lhs,
	                  const Element<typename algebra_traits<Algebra>::base_space, T>& rhs) noexcept
		-> Multivector<Algebra, T>
	{
		using Traits = algebra_traits<Algebra>;
		using Metric = Traits::metric_type;
		Multivector<Algebra, T> result;
		auto scalar = coefficient_traits<T>::zero();
		for (std::size_t first = 0; first < Traits::vector_dimension; ++first)
		{
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			scalar += static_cast<T>(Metric::entries.at(first)) * lhs[first] * rhs[first];
			for (std::size_t second = first + 1; second < Traits::vector_dimension; ++second)
			{
				const auto mask = Traits::vector_mask(first) | Traits::vector_mask(second);
				// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
				result[mask] = (lhs[first] * rhs[second]) - (lhs[second] * rhs[first]);
			}
		}
		// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		result[0] = scalar;
		return result;
	}
} // namespace almond::math::ga
