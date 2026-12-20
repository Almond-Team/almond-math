#pragma once
#include "almond/math/exterior/power.hpp"
#include "almond/math/ga/sparse.hpp"
namespace almond::math::ga
{
	namespace detail
	{
		template <CliffordAlgebra A, std::size_t K>
		consteval auto grade_support()
		{
			using V = typename algebra_traits<A>::base_space;
			constexpr auto count = exterior::PowerSpace<V, K>::size;
			SupportPlan<count> result;
			for (std::size_t j = 0; j < count; ++j)
			{
				const auto indices = *exterior::axes<V, K>(j);
				for (auto i : indices)
					result.masks.at(j) |= algebra_traits<A>::vector_mask(i);
			}
			result.size = count;
			return result;
		}
	} // namespace detail
	template <detail::CliffordAlgebra A, std::size_t K, typename T = float>
	requires(K <= algebra_traits<A>::vector_dimension)
	using Homogeneous = typename detail::ResultFor<A, T, detail::grade_support<A, K>()>::type;
	template <detail::CliffordAlgebra A, std::size_t K, typename T>
	[[nodiscard]] constexpr auto
	embed_exterior(const exterior::KVector<typename algebra_traits<A>::base_space, K, T>& x) noexcept
		-> Homogeneous<A, K, T>
	{
		Homogeneous<A, K, T> result;
		for (std::size_t j = 0; j < result.support.size(); ++j)
			result.coefficients().at(j) = exterior::basis::component(x, j);
		return result;
	}
	template <std::size_t K, typename A, typename T, std::size_t... M>
	[[nodiscard]] constexpr auto exterior_part(const SparseMV<A, T, M...>& x) noexcept
	{
		exterior::KVector<typename algebra_traits<A>::base_space, K, T> result;
		constexpr auto masks = Homogeneous<A, K, T>::support;
		for (std::size_t j = 0; j < masks.size(); ++j)
			exterior::basis::component(result, j) = x.coefficient(masks.at(j));
		return result;
	}
	template <std::size_t K, typename A, typename T>
	[[nodiscard]] constexpr auto exterior_part(const DenseMV<A, T>& x) noexcept
	{
		exterior::KVector<typename algebra_traits<A>::base_space, K, T> result;
		constexpr auto masks = Homogeneous<A, K, T>::support;
		for (std::size_t j = 0; j < masks.size(); ++j)
			exterior::basis::component(result, j) = x.at({masks.at(j)});
		return result;
	}
} // namespace almond::math::ga
