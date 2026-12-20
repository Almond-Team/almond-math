#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <span>
#include <tuple>
#include <utility>

#include "almond/math/tensor/power.hpp"

namespace almond::math::tensor
{
	namespace powers
	{
		template <std::size_t N, typename Function>
		constexpr void each_degree(Function function)
		{
			[&]<std::size_t... I>(std::index_sequence<I...>)
			{
				(function.template operator()<I>(), ...);
			}(std::make_index_sequence<N + 1>{});
		}

		template <typename V, typename T, typename Sequence>
		struct storage;
		template <typename V, typename T, std::size_t... I>
		struct storage<V, T, std::index_sequence<I...>>
		{
			using type = std::tuple<Power<V, I, T>...>;
		};

		/// Sum all coefficient counts before instantiating the tuple or its index sequence.
		template <typename V, typename T>
		consteval auto fits(std::size_t n) -> bool
		{
			constexpr auto dimension = space_traits<V>::dimension;
			constexpr auto limit = std::numeric_limits<std::size_t>::max() / sizeof(T);
			if constexpr (dimension == 1)
				return n < limit;
			std::size_t total = 1, power = 1;
			for (std::size_t i = 0; i < n; ++i)
			{
				if (power > (limit - total) / dimension)
					return false;
				power *= dimension;
				total += power;
			}
			return true;
		}
	} // namespace powers

	template <CoordinateSpace V, std::size_t N, ZeroCoefficient T = float>
	requires(powers::fits<V, T>(N))
	class Graded
	{
	public:
		static constexpr std::size_t degree = N;
		constexpr Graded() noexcept
		{
			powers::each_degree<N>(
				[&]<std::size_t I>()
				{
					auto& term = std::get<I>(terms_);
					std::ranges::fill(std::span{term.coefficients().data(), Power<V, I, T>::shape_type::size},
					                  coefficient_traits<T>::zero());
				});
		}
		template <std::size_t I>
		requires(I <= N)
		[[nodiscard]] constexpr auto get(this auto& self) noexcept -> auto&
		{
			return std::get<I>(self.terms_);
		}

	private:
		typename powers::storage<V, T, std::make_index_sequence<N + 1>>::type terms_{};
	};

	template <typename V, std::size_t N, std::size_t M, AdditiveCoefficient T>
	[[nodiscard]] constexpr auto operator+(const Graded<V, N, T>& a, const Graded<V, M, T>& b) noexcept
	{
		Graded<V, std::max(N, M), T> sum;
		powers::each_degree<N>(
			[&]<std::size_t I>()
			{
				sum.template get<I>() = a.template get<I>();
			});
		powers::each_degree<M>(
			[&]<std::size_t I>()
			{
				sum.template get<I>() += b.template get<I>();
			});
		return sum;
	}

	/// Degrees above K are discarded without building their tensors.
	template <std::size_t K, typename V, std::size_t N, std::size_t M, LinearCoefficient T>
	[[nodiscard]] constexpr auto truncated_product(const Graded<V, N, T>& a, const Graded<V, M, T>& b) noexcept
	{
		Graded<V, K, T> result;
		powers::each_degree<std::min(N, K)>(
			[&]<std::size_t I>()
			{
				powers::each_degree<std::min(M, K - I)>(
					[&]<std::size_t J>()
					{
						result.template get<I + J>() += product(a.template get<I>(), b.template get<J>());
					});
			});
		return result;
	}

	template <typename V, std::size_t N, std::size_t M, LinearCoefficient T>
	requires(detail::size_sum(N, M).has_value() && powers::fits<V, T>(N + M))
	[[nodiscard]] constexpr auto product(const Graded<V, N, T>& a, const Graded<V, M, T>& b) noexcept
	{
		return truncated_product<N + M>(a, b);
	}
} // namespace almond::math::tensor
