#pragma once
#include "almond/math/polynomial/calculus.hpp"

namespace almond::math::polynomial
{
	template <detail::StorageCoefficient T, std::size_t... Degrees>
	requires(sizeof...(Degrees) > 0 && ((Degrees < std::numeric_limits<std::size_t>::max()) && ...))
	struct Multivariate
	{
		static constexpr auto rank = sizeof...(Degrees);
		static constexpr Index<rank> degrees{Degrees...};
		using shape_type = Shape<(Degrees + 1)...>;
		Coefficients<T, shape_type> coefficients{};
		std::array<Domain, rank> domains{};

		template <std::size_t Axis>
		requires(Axis < rank)
		[[nodiscard]] auto partial(std::size_t order = 1) const -> Multivariate
		{
			Multivariate result{};
			result.domains = domains;
			if (order > degrees[Axis])
				return result;
			detail::visit_indices(shape_type::extents,
			                      [&](auto index)
			                      {
									  if (index[Axis] >= order)
									  {
										  auto term = coefficients.at(index);
										  for (std::size_t k = 0; k < order; ++k)
											  term = algebra::times(term, index[Axis] - k);
										  index[Axis] -= order;
										  result.coefficients.at(index) = term;
									  }
									  return true;
								  });
			return result;
		}

		template <std::size_t... I>
		requires(sizeof...(I) == rank && ((I < rank) && ...) &&
		         []
		         {
					 std::array<bool, rank> used{};
					 for (auto i : Index<rank>{I...})
					 {
						 if (used[i])
							 return false;
						 used[i] = true;
					 }
					 return true;
				 }())
		[[nodiscard]] auto permute() const
		{
			Multivariate<T, degrees[I]...> result;
			result.domains = {domains[I]...};
			detail::visit_indices(shape_type::extents,
			                      [&](auto index)
			                      {
									  result.coefficients.at({index[I]...}) = coefficients.at(index);
									  return true;
								  });
			return result;
		}
		[[nodiscard]] auto evaluate(const std::array<T, rank>& x) const -> T
		{
			return evaluate_axis<rank>({}, x);
		}

	private:
		template <std::size_t N>
		auto evaluate_axis(Index<rank> index, const std::array<T, rank>& x) const -> T
		{
			if constexpr (N == 0)
				return coefficients.at(index);
			else
			{
				index[N - 1] = degrees[N - 1];
				auto result = evaluate_axis<N - 1>(index, x);
				while (index[N - 1])
				{
					--index[N - 1];
					result = result * x[N - 1] + evaluate_axis<N - 1>(index, x);
				}
				return result;
			}
		}
	};
} // namespace almond::math::polynomial
