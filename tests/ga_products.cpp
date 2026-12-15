#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

#include "almond/math/ga/sparse.hpp"
#include "runtime_cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		namespace cl = almond::math::ga;

		template <typename Algebra, std::size_t... Masks>
		concept ValidSparse = requires { typename cl::SparseMV<Algebra, float, Masks...>; };
		static_assert(!ValidSparse<cl::Ega3<>, 1, 1>);
		static_assert(!ValidSparse<cl::Ega3<>, 8>);
		using EgaVector = cl::SparseMV<cl::Ega3<>, float, 1, 2, 4>;
		using PgaNull = cl::SparseMV<cl::Pga3<>, float, 1>;
		using Even = cl::SparseMV<cl::Ega3<>, float, 0, 3, 5, 6>;
		using Bivector = cl::SparseMV<cl::Ega3<>, float, 3, 5, 6>;
		static_assert(std::same_as<decltype(cl::geometric_product(EgaVector{}, EgaVector{})), Even>);
		static_assert(std::same_as<decltype(cl::wedge(EgaVector{}, EgaVector{})), Bivector>);
		static_assert(std::same_as<decltype(cl::grade<2>(Even{})), Bivector>);
		static_assert(
			std::same_as<decltype(cl::geometric_product(PgaNull{}, PgaNull{})), cl::SparseMV<cl::Pga3<>, float>>);
		static_assert(!std::convertible_to<Even, Bivector>);

		template <typename Left, typename Right>
		concept Product = requires(Left lhs, Right rhs) { geometric_product(lhs, rhs); };
		static_assert(!Product<EgaVector, PgaNull>);

		constexpr EgaVector axis{{1.0F, 0.0F, 0.0F}};
		constexpr auto parallel = cl::wedge(axis, axis);
		static_assert(parallel.coefficient(3) == 0.0F && parallel.support.size() == 3);

		template <typename Algebra>
		auto sparse_matches_dense() -> bool
		{
			using Left = cl::SparseMV<Algebra, double, 0, 1, 2, 7>;
			using Right = cl::SparseMV<Algebra, double, 1, 3, 5, 6>;
			constexpr Left lhs{{2.0, -3.0, 4.0, 1.0}};
			constexpr Right rhs{{0.0, 1.0, -2.0, 3.0}};
			const auto full_lhs = cl::to_dense(lhs);
			const auto full_rhs = cl::to_dense(rhs);
			const auto compare = [](const auto& partial, const auto& full)
			{
				const auto expanded = cl::to_dense(partial);
				constexpr auto size = algebra_traits<Algebra>::blade_count;
				return std::ranges::equal(std::span{expanded.coefficients().data(), size},
				                          std::span{full.coefficients().data(), size});
			};
			return compare(cl::geometric_product(lhs, rhs), cl::geometric_product(full_lhs, full_rhs)) &&
			       compare(cl::wedge(lhs, rhs), cl::wedge(full_lhs, full_rhs)) &&
			       compare(cl::left_contract(lhs, rhs), cl::left_contract(full_lhs, full_rhs)) &&
			       compare(cl::right_contract(lhs, rhs), cl::right_contract(full_lhs, full_rhs)) &&
			       compare(lhs + rhs, full_lhs + full_rhs) && compare(cl::reverse(lhs), cl::reverse(full_lhs)) &&
			       compare(cl::grade<1>(lhs), cl::grade<1>(full_lhs)) &&
			       cl::project<2>(full_lhs).coefficient(2) == lhs.coefficient(2);
		}

		// Independent reference: insert each generator of the right word in sorted order.
		template <typename Algebra>
		auto reference_term(std::size_t lhs, std::size_t rhs) -> cl::detail::BladeTerm
		{
			using Traits = algebra_traits<Algebra>;
			using Metric = Traits::metric_type;
			std::vector<std::size_t> word;
			for (std::size_t axis = 0; axis < Traits::vector_dimension; ++axis)
			{
				if ((lhs & Traits::vector_mask(axis)) != 0)
				{
					word.push_back(axis);
				}
			}
			int weight = 1;
			for (std::size_t axis = 0; axis < Traits::vector_dimension; ++axis)
			{
				if ((rhs & Traits::vector_mask(axis)) == 0)
				{
					continue;
				}
				auto position = std::ranges::upper_bound(word, axis);
				if (((word.end() - position) % 2) != 0)
				{
					weight = -weight;
				}
				if (position != word.begin() && *(position - 1) == axis)
				{
					weight *= Metric::entries.at(axis);
					word.erase(position - 1);
				}
				else
				{
					word.insert(position, axis);
				}
			}
			std::size_t mask = 0;
			for (auto axis : word)
			{
				mask |= Traits::vector_mask(axis);
			}
			return {mask, weight};
		}

		template <typename Algebra>
		auto laws() -> bool
		{
			constexpr auto size = algebra_traits<Algebra>::blade_count;
			using Dense = cl::DenseMV<Algebra, double>;
			for (std::size_t lhs = 0; lhs < size; ++lhs)
			{
				for (std::size_t rhs = 0; rhs < size; ++rhs)
				{
					const auto expected = reference_term<Algebra>(lhs, rhs);
					const auto pair = cl::detail::blade_product<Algebra>(lhs, rhs);
					Dense first;
					Dense second;
					Dense reference;
					// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
					first[lhs] = 1.0;
					second[rhs] = 1.0;
					reference[expected.mask] = static_cast<double>(expected.weight);
					// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
					const auto forward = cl::geometric_product(first, second);
					const auto reversal = cl::reverse(forward);
					const auto backward = cl::geometric_product(cl::reverse(second), cl::reverse(first));
					if (pair != expected ||
					    !std::ranges::equal(std::span{forward.coefficients().data(), size},
					                        std::span{reference.coefficients().data(), size}) ||
					    !std::ranges::equal(std::span{reversal.coefficients().data(), size},
					                        std::span{backward.coefficients().data(), size}))
					{
						return false;
					}
					for (std::size_t third = 0; third < size; ++third)
					{
						const auto second_pair = cl::detail::blade_product<Algebra>(rhs, third);
						const auto first_term = cl::detail::blade_product<Algebra>(pair.mask, third);
						const auto second_term = cl::detail::blade_product<Algebra>(lhs, second_pair.mask);
						if (first_term.mask != second_term.mask ||
						    first_term.weight * pair.weight != second_term.weight * second_pair.weight)
						{
							return false;
						}
					}
				}
			}
			return true;
		}

		constexpr auto contraction_and_grade() -> bool
		{
			cl::DenseMV<cl::Ega3<>> first, second;
			// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			first[1] = 1.0F;
			second[3] = 1.0F;
			return cl::wedge(first, second)[2] == 0.0F && cl::left_contract(first, second)[2] == 1.0F &&
			       cl::right_contract(second, first)[2] == -1.0F && cl::grade_involution(first)[1] == -1.0F;
			// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		}
		static_assert(contraction_and_grade());
	} // namespace

	auto ga_products() -> bool
	{
		return laws<cl::Ega3<>>() && laws<cl::Pga3<>>() && laws<cl::Cga3<>>() && sparse_matches_dense<cl::Ega3<>>() &&
		       sparse_matches_dense<cl::Pga3<>>() && sparse_matches_dense<cl::Cga3<>>();
	}
} // namespace almond::math::tests
