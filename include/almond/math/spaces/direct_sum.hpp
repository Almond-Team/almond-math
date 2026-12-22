#pragma once

#include <array>
#include <tuple>
#include <utility>

#include "almond/math/linalg/matrix_ops.hpp"
#include "almond/math/tensor/symmetry.hpp"

namespace almond::math
{
	namespace sum_detail
	{
		template <CoordinateSpace... S>
		struct Blocks
		{
			using Types = std::tuple<S...>;
			static constexpr auto offsets = [] consteval
			{
				std::array<std::size_t, sizeof...(S) + 1> result{};
				std::size_t i{};
				for (auto d : std::array{space_traits<S>::dimension...})
				{
					result[i + 1] = detail::size_sum(result[i], d).value();
					++i;
				}
				return result;
			}();
		};
		template <class>
		struct Traits;
		template <std::size_t N, class... S>
		struct Traits<VectorSpace<N, Blocks<S...>>> : Blocks<S...> {};
	} // namespace sum_detail

	/// Tags and order are part of the type. Repeated summands remain addressable by index.
	template <CoordinateSpace... S>
	requires(sizeof...(S) > 0)
	using DirectSum = VectorSpace<sum_detail::Blocks<S...>::offsets.back(), sum_detail::Blocks<S...>>;

	template <class S>
	concept SumSpace = requires { typename sum_detail::Traits<S>::Types; };

	template <std::size_t I, SumSpace S>
	using Summand = std::tuple_element_t<I, typename sum_detail::Traits<S>::Types>;

	template <class... S>
	struct dual_space<DirectSum<S...>> : std::type_identity<DirectSum<dual_t<S>...>> {};

	template <std::size_t I, SumSpace S, detail::ValueCoefficient T>
	[[nodiscard]] constexpr auto extract(const Element<S, T>& x) noexcept -> Element<Summand<I, S>, T>
	{
		Element<Summand<I, S>, T> result;
		for (std::size_t i = 0; i < space_traits<Summand<I, S>>::dimension; ++i)
			detail::coordinate(result, i) = x[sum_detail::Traits<S>::offsets[I] + i];
		return result;
	}
	template <std::size_t I, SumSpace S, detail::ValueCoefficient T>
	[[nodiscard]] constexpr auto inject(const Element<Summand<I, S>, T>& x) noexcept -> Element<S, T>
	{
		Element<S, T> result;
		for (std::size_t i = 0; i < space_traits<Summand<I, S>>::dimension; ++i)
			result[sum_detail::Traits<S>::offsets[I] + i] = detail::coordinate(x, i);
		return result;
	}
	template <SumSpace S, detail::ValueCoefficient T, CoordinateSpace... Parts>
	requires std::same_as<S, DirectSum<Parts...>>
	[[nodiscard]] constexpr auto join(const Element<Parts, T>&... parts) noexcept -> Element<S, T>
	{
		Element<S, T> result;
		std::size_t offset{};
		auto append = [&]<typename P>(const Element<P, T>& x)
		{
			for (std::size_t i = 0; i < space_traits<P>::dimension; ++i)
				result[offset++] = detail::coordinate(x, i);
		};
		(append(parts), ...);
		return result;
	}
	template <SumSpace S, detail::ValueCoefficient T>
	[[nodiscard]] constexpr auto split(const Element<S, T>& x) noexcept
	{
		return [&]<std::size_t... I>(std::index_sequence<I...>)
		{
			return std::tuple{extract<I>(x)...};
		}(std::make_index_sequence<std::tuple_size_v<typename sum_detail::Traits<S>::Types>>{});
	}
	template <std::size_t Row, std::size_t Column, SumSpace From, SumSpace To, detail::ValueCoefficient T>
	[[nodiscard]] constexpr auto map_block(const linalg::LinearMap<From, To, T>& a) noexcept
		-> linalg::LinearMap<Summand<Column, From>, Summand<Row, To>, T>
	{
		linalg::LinearMap<Summand<Column, From>, Summand<Row, To>, T> result;
		for (std::size_t i = 0; i < space_traits<Summand<Row, To>>::dimension; ++i)
			for (std::size_t j = 0; j < space_traits<Summand<Column, From>>::dimension; ++j)
				result(i, j) =
					a(i + sum_detail::Traits<To>::offsets[Row], j + sum_detail::Traits<From>::offsets[Column]);
		return result;
	}
	template <std::size_t Row, std::size_t Column, SumSpace From, SumSpace To, detail::ValueCoefficient T>
	constexpr void set_map_block(linalg::LinearMap<From, To, T>& a,
	                             const linalg::LinearMap<Summand<Column, From>, Summand<Row, To>, T>& block) noexcept
	{
		for (std::size_t i = 0; i < space_traits<Summand<Row, To>>::dimension; ++i)
			for (std::size_t j = 0; j < space_traits<Summand<Column, From>>::dimension; ++j)
				a(i + sum_detail::Traits<To>::offsets[Row], j + sum_detail::Traits<From>::offsets[Column]) =
					block(i, j);
	}

	template <std::size_t Row, std::size_t Column, SumSpace S, CommutativeCoefficient T>
	[[nodiscard]] constexpr auto symmetric_block(const tensor::SymmetricSquare<S, T>& form) noexcept
	{
		linalg::LinearMap<S, S, T> matrix;
		matrix.coefficients() = tensor::expand(form).coefficients();
		return map_block<Row, Column>(matrix);
	}

	/// Returns the linear map to the explicitly reordered and optionally rescaled sum.
	/// Scales follow the new order. Dual action is the ordinary linalg::pullback.
	template <SumSpace S, std::size_t... I, detail::SupportedCoefficient T = double>
	[[nodiscard]] constexpr auto
	block_permutation(std::array<T, sizeof...(I)> scales = std::array{(static_cast<void>(I), T{1})...}) noexcept
	{
		constexpr std::array order{I...};
		static_assert(order.size() == std::tuple_size_v<typename sum_detail::Traits<S>::Types>);
		static_assert(
			[](auto indices)
			{
				std::array<bool, sizeof...(I)> seen{};
				for (auto i : indices)
				{
					if (i >= seen.size() || seen[i])
						return false;
					seen[i] = true;
				}
				return true;
			}(order));
		linalg::LinearMap<S, DirectSum<Summand<I, S>...>, T> result;
		constexpr auto offsets = sum_detail::Traits<S>::offsets;
		std::size_t row{};
		for (std::size_t k = 0; k < order.size(); ++k)
			for (auto j = offsets[order[k]]; j < offsets[order[k] + 1]; ++j)
				result(row++, j) = scales[k];
		return result;
	}
} // namespace almond::math
