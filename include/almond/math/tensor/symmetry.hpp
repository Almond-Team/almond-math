#pragma once

#include <algorithm>
#include <cstddef>
#include <expected>
#include <numeric>
#include <optional>

#include "almond/math/core/detail/logical_indices.hpp"
#include "almond/math/core/numeric_error.hpp"
#include "almond/math/tensor/map.hpp"

namespace almond::math::tensor
{
	namespace symmetry
	{
		consteval auto factorial(std::size_t n) -> std::optional<std::size_t>
		{
			std::size_t product = 1;
			for (std::size_t i = 2; i <= n; ++i)
			{
				auto next = detail::size_product(product, i);
				if (!next)
					return std::nullopt;
				product = *next;
			}
			return product;
		}
		template <typename... Factors>
		inline constexpr bool homogeneous = true;
		template <typename First, typename... Rest>
		inline constexpr bool homogeneous<First, Rest...> = (std::same_as<First, Rest> && ...);

		template <bool Alternating, typename T, typename... F>
		constexpr auto project(const Element<ProductSpace<F...>, T>& source) noexcept
		{
			constexpr auto rank = sizeof...(F);
			constexpr auto count = *factorial(rank);
			Element<ProductSpace<F...>, T> result;
			detail::visit_indices(decltype(result)::shape_type::extents,
			                      [&](const auto& dest)
			                      {
									  Index<rank> permutation{};
									  std::iota(permutation.begin(), permutation.end(), std::size_t{});
									  T sum = source.at(dest);
									  while (std::ranges::next_permutation(permutation).found)
									  {
										  Index<rank> index{};
										  bool negative = false;
										  for (std::size_t i = 0; i < rank; ++i)
										  {
											  index.at(i) = dest.at(permutation.at(i));
											  if constexpr (Alternating)
												  for (std::size_t j = 0; j < i; ++j)
													  if (permutation.at(j) > permutation.at(i))
														  negative = !negative;
										  }
										  auto entry = source.at(index);
										  if constexpr (Alternating)
											  if (negative)
												  entry = -entry;
										  sum = sum + entry;
									  }
									  result.at(dest) = coefficient_traits<T>::divide_by_count(sum, count);
									  return true;
								  });
			return result;
		}
	} // namespace symmetry

	template <AverageCoefficient T, typename... F>
	requires(CommutativeCoefficient<T> && symmetry::homogeneous<F...> && symmetry::factorial(sizeof...(F)).has_value())
	[[nodiscard]] constexpr auto symmetrize(const Element<ProductSpace<F...>, T>& source) noexcept
	{
		return symmetry::project<false>(source);
	}
	template <AverageCoefficient T, typename... F>
	requires(CommutativeCoefficient<T> && NegatableCoefficient<T> && symmetry::homogeneous<F...> &&
	         symmetry::factorial(sizeof...(F)).has_value())
	[[nodiscard]] constexpr auto alternate(const Element<ProductSpace<F...>, T>& source) noexcept
	{
		return symmetry::project<true>(source);
	}

	/// Upper triangular entries in row order, without off-diagonal weights.
	template <CoordinateSpace V>
	requires(detail::size_sum(space_traits<V>::dimension, 1).has_value() &&
	         checked_binomial(space_traits<V>::dimension + 1, 2).has_value())
	struct SymmetricSpace {};
} // namespace almond::math::tensor

namespace almond::math
{
	template <typename V>
	struct space_traits<tensor::SymmetricSpace<V>>
	{
		static constexpr std::size_t dimension = *checked_binomial(space_traits<V>::dimension + 1, 2);
		using shape_type = Shape<dimension>;
	};
	template <typename V>
	inline constexpr bool enable_coordinates<tensor::SymmetricSpace<V>> = true;
} // namespace almond::math

namespace almond::math::tensor
{
	template <typename V, CommutativeCoefficient T>
	using SymmetricSquare = Element<SymmetricSpace<V>, T>;

	template <typename V, CommutativeCoefficient T>
	[[nodiscard]] constexpr auto expand(const SymmetricSquare<V, T>& source) noexcept -> Element<ProductSpace<V, V>, T>
	{
		Element<ProductSpace<V, V>, T> result;
		std::size_t index = 0;
		for (std::size_t i = 0; i < space_traits<V>::dimension; ++i)
			for (std::size_t j = i; j < space_traits<V>::dimension; ++j)
			{
				result(i, j) = source.at({index++});
				result(j, i) = result(i, j);
			}
		return result;
	}

	template <typename V, CommutativeCoefficient T>
	requires std::equality_comparable<T>
	[[nodiscard]] constexpr auto compact(const Element<ProductSpace<V, V>, T>& source) noexcept
		-> std::expected<SymmetricSquare<V, T>, NumericError>
	{
		SymmetricSquare<V, T> result;
		std::size_t index = 0;
		for (std::size_t i = 0; i < space_traits<V>::dimension; ++i)
			for (std::size_t j = i; j < space_traits<V>::dimension; ++j)
			{
				if (source(i, j) != source(j, i))
					return std::unexpected(NumericError::invalid_argument);
				result.at({index++}) = source(i, j);
			}
		return result;
	}

	template <typename From, typename To, detail::SupportedCoefficient T>
	requires(detail::is_vector_space<From> && detail::is_vector_space<To>)
	[[nodiscard]] constexpr auto transport_covariance(const linalg::LinearMap<From, To, T>& a,
	                                                  const SymmetricSquare<From, T>& covariance) noexcept
		-> SymmetricSquare<To, T>
	{
		const auto full = pushforward(a, a, expand(covariance));
		SymmetricSquare<To, T> result;
		std::size_t index = 0;
		for (std::size_t i = 0; i < space_traits<To>::dimension; ++i)
			for (std::size_t j = i; j < space_traits<To>::dimension; ++j)
				result.at({index++}) = full(i, j);
		return result;
	}
} // namespace almond::math::tensor
