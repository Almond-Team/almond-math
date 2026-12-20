#pragma once

#include <utility>

#include "almond/math/exterior/power.hpp"
#include "almond/math/linalg/metric.hpp"

namespace almond::math::exterior
{
	template <typename V, std::size_t K, ExteriorCoefficient T>
	[[nodiscard]] constexpr auto reverse(const KVector<V, K, T>& x) noexcept
	{
		if constexpr (K % 4 < 2)
			return x;
		else
			return -x;
	}
	template <typename V, std::size_t K, ExteriorCoefficient T>
	[[nodiscard]] constexpr auto grade_involution(const KVector<V, K, T>& x) noexcept
	{
		if constexpr (K % 2 == 0)
			return x;
		else
			return -x;
	}

	namespace basis
	{
		/// Exterior image of a basis word. Used also for non-diagonal metric lowering.
		template <typename V, typename W, typename T, std::size_t K>
		requires(K <= space_traits<W>::dimension)
		[[nodiscard]] constexpr auto column_wedge(const linalg::LinearMap<V, W, T>& map, Index<K> word) noexcept
		{
			auto multiply = [&]<std::size_t J>(auto&& self, std::integral_constant<std::size_t, J>)
			{
				if constexpr (J == 0)
					return *basis_element<W, 0, T>(0);
				else
					return wedge(self(self, std::integral_constant<std::size_t, J - 1>{}),
					             vector(linalg::column(map, word.at(J - 1))));
			};
			return multiply(multiply, std::integral_constant<std::size_t, K>{});
		}

		template <typename V, typename W, std::size_t K, ExteriorCoefficient T>
		requires UnitCoefficient<T>
		[[nodiscard]] constexpr auto image(const linalg::LinearMap<V, W, T>& map, const KVector<V, K, T>& x) noexcept
		{
			if constexpr (K > space_traits<W>::dimension)
				return Zero<W, K, T>{};
			else
			{
				auto result = zero<W, K, T>();
				for (std::size_t i = 0; i < PowerSpace<V, K>::size; ++i)
					result += column_wedge(map, *axes<V, K>(i)) * component(x, i);
				return result;
			}
		}

		template <bool Left, typename V, std::size_t P, std::size_t Q, ExteriorCoefficient T>
		requires(P <= Q)
		[[nodiscard]] constexpr auto contract(const Form<V, P, T>& form, const KVector<V, Q, T>& x) noexcept
		{
			auto result = zero<V, Q - P, T>();
			for (std::size_t i = 0; i < PowerSpace<V, P>::size; ++i)
			{
				auto alpha = *axes<V, P>(i);
				for (std::size_t j = 0; j < PowerSpace<V, Q - P>::size; ++j)
				{
					auto complement = *axes<V, Q - P>(j);
					const auto term = Left ? merge(alpha, complement) : merge(complement, alpha);
					if (term.sign == 0)
						continue;
					const auto contribution = component(form, i) * component(x, term.slot);
					auto& out = component(result, j);
					out = out + (term.sign > 0 ? contribution : -contribution);
				}
			}
			return result;
		}
	} // namespace basis

	template <typename V, std::size_t P, std::size_t Q, ExteriorCoefficient T>
	requires(P <= Q)
	[[nodiscard]] constexpr auto left_contract(const Form<V, P, T>& form, const KVector<V, Q, T>& x) noexcept
	{
		return basis::contract<true>(form, x);
	}
	template <typename V, std::size_t P, std::size_t Q, ExteriorCoefficient T>
	requires(P <= Q)
	[[nodiscard]] constexpr auto right_contract(const KVector<V, Q, T>& x, const Form<V, P, T>& form) noexcept
	{
		return basis::contract<false>(form, x);
	}

	template <typename V, std::size_t P, std::size_t Q, detail::SupportedCoefficient T>
	requires(P <= Q)
	[[nodiscard]] auto left_contract(const linalg::Metric<V, T>& metric, const KVector<V, P, T>& a,
	                                 const KVector<V, Q, T>& b) noexcept
	{
		return left_contract(basis::image(metric.flat(), a), b);
	}
	template <typename V, std::size_t P, std::size_t Q, detail::SupportedCoefficient T>
	requires(P <= Q)
	[[nodiscard]] auto right_contract(const linalg::Metric<V, T>& metric, const KVector<V, Q, T>& a,
	                                  const KVector<V, P, T>& b) noexcept
	{
		return right_contract(a, basis::image(metric.flat(), b));
	}

	template <typename V, std::size_t K, detail::SupportedCoefficient T>
	[[nodiscard]] auto squared_norm(const linalg::Metric<V, T>& metric, const KVector<V, K, T>& x) noexcept -> T
	{
		return left_contract(metric, x, x).at({});
	}

	/// The Gram determinant is signed in indefinite signature.
	template <typename Basis, typename V, detail::SupportedCoefficient T>
	[[nodiscard]] auto gram_determinant(const linalg::Metric<V, T>& metric,
	                                    const linalg::LinearMap<Basis, V, T>& columns) noexcept -> T
	{
		return linalg::determinant(linalg::compose(linalg::dual_map(columns), linalg::compose(metric.flat(), columns)));
	}
} // namespace almond::math::exterior
