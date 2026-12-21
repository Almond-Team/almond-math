#pragma once

#include <bit>
#include <cstddef>

#include "almond/math/ga/models.hpp"

namespace almond::math::ga::detail
{
	struct BladeTerm
	{
		std::size_t mask;
		int weight;

		constexpr auto operator==(const BladeTerm&) const noexcept -> bool = default;
	};

	enum class Product
	{
		geometric,
		exterior,
		left,
		right
	};

	[[nodiscard]] constexpr auto reverse_sign(std::size_t grade) noexcept -> int
	{
		const auto residue = grade % 4;
		return residue < 2 ? 1 : -1;
	}

	template <CliffordAlgebra Algebra, Product Operation = Product::geometric>
	[[nodiscard]] constexpr auto blade_product(std::size_t left, std::size_t right) noexcept -> BladeTerm
	{
		using Traits = algebra_traits<Algebra>;
		using Metric = Traits::metric_type;
		const auto mask = left ^ right;
		const auto common = left & right;
		int weight = 1;
		if constexpr (Operation == Product::exterior)
		{
			if (common != 0)
			{
				return {mask, 0};
			}
		}
		if constexpr (Operation == Product::left || Operation == Product::right)
		{
			const auto lhs_grade = Traits::blade_grade(left);
			const auto rhs_grade = Traits::blade_grade(right);
			const auto outer = Operation == Product::left ? rhs_grade : lhs_grade;
			const auto inner = Operation == Product::left ? lhs_grade : rhs_grade;
			if (outer < inner || Traits::blade_grade(mask) != outer - inner)
			{
				return {mask, 0};
			}
			weight = reverse_sign(inner);
		}
		for (std::size_t axis = 0; axis < Traits::vector_dimension; ++axis)
		{
			const auto bit = Traits::vector_mask(axis);
			if ((left & bit) != 0)
			{
				if ((std::popcount(right & (bit - 1)) % 2) != 0)
				{
					weight = -weight;
				}
				if ((common & bit) != 0)
				{
					weight *= Metric::entries.at(axis);
				}
			}
		}
		return {mask, weight};
	}

	template <Product Operation, CliffordAlgebra Algebra, CliffordCoefficient T>
	[[nodiscard]] constexpr auto dense_product(const Multivector<Algebra, T>& lhs,
	                                           const Multivector<Algebra, T>& rhs) noexcept -> Multivector<Algebra, T>
	{
		constexpr auto size = algebra_traits<Algebra>::blade_count;
		Multivector<Algebra, T> result;
		for (std::size_t first = 0; first < size; ++first)
		{
			for (std::size_t second = 0; second < size; ++second)
			{
				const auto term = blade_product<Algebra, Operation>(first, second);
				if (term.weight != 0)
				{
					// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
					const auto term_value = lhs[first] * rhs[second];
					result[term.mask] = result[term.mask] + (term.weight > 0 ? term_value : -term_value);
				}
			}
		}
		return result;
	}

	template <bool Reverse, CliffordAlgebra Algebra, almond::math::detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto signed_grades(Multivector<Algebra, T> value) noexcept -> Multivector<Algebra, T>
	{
		using Traits = algebra_traits<Algebra>;
		for (std::size_t mask = 0; mask < Traits::blade_count; ++mask)
		{
			const auto grade = Traits::blade_grade(mask);
			if (Reverse ? reverse_sign(grade) < 0 : (grade % 2) != 0)
			{
				// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
				value[mask] = -value[mask];
			}
		}
		return value;
	}
} // namespace almond::math::ga::detail

namespace almond::math::ga
{
	template <detail::CliffordAlgebra Algebra, detail::CliffordCoefficient T>
	[[nodiscard]] constexpr auto geometric_product(const Multivector<Algebra, T>& lhs,
	                                               const Multivector<Algebra, T>& rhs) noexcept
		-> Multivector<Algebra, T>
	{
		return detail::dense_product<detail::Product::geometric>(lhs, rhs);
	}

	template <detail::CliffordAlgebra Algebra, almond::math::detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto wedge(const Multivector<Algebra, T>& lhs, const Multivector<Algebra, T>& rhs) noexcept
		-> Multivector<Algebra, T>
	{
		return detail::dense_product<detail::Product::exterior>(lhs, rhs);
	}

	/// On homogeneous values, selects grade s-r of reverse(A_r) B_s for r <= s.
	template <detail::CliffordAlgebra Algebra, almond::math::detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto left_contract(const Multivector<Algebra, T>& lhs,
	                                           const Multivector<Algebra, T>& rhs) noexcept -> Multivector<Algebra, T>
	{
		return detail::dense_product<detail::Product::left>(lhs, rhs);
	}

	/// On homogeneous values, selects grade r-s of A_r reverse(B_s) for r >= s.
	template <detail::CliffordAlgebra Algebra, almond::math::detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto right_contract(const Multivector<Algebra, T>& lhs,
	                                            const Multivector<Algebra, T>& rhs) noexcept -> Multivector<Algebra, T>
	{
		return detail::dense_product<detail::Product::right>(lhs, rhs);
	}

	template <detail::CliffordAlgebra Algebra, almond::math::detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto reverse(Multivector<Algebra, T> value) noexcept -> Multivector<Algebra, T>
	{
		return detail::signed_grades<true>(value);
	}

	template <detail::CliffordAlgebra Algebra, almond::math::detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto grade_involution(Multivector<Algebra, T> value) noexcept -> Multivector<Algebra, T>
	{
		return detail::signed_grades<false>(value);
	}
} // namespace almond::math::ga
