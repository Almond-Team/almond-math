#pragma once

#include <algorithm>
#include <functional>
#include <type_traits>

#include "almond/math/core/detail/logical_indices.hpp"
#include "almond/math/tensor/product.hpp"

namespace almond::math::tensor
{
	/// Identifies one left axis and one right axis, both zero-based.
	template <std::size_t Left, std::size_t Right>
	struct Axes
	{
		static constexpr auto left = Left;
		static constexpr auto right = Right;
	};

	template <typename T, typename... F>
	[[nodiscard]] constexpr auto view(View<T, F...> value) noexcept
	{
		return value;
	}

	namespace contractions
	{
		template <typename A>
		using Reader = decltype(view(std::declval<const A&>()));
		template <typename A>
		using Coefficient = std::remove_const_t<typename A::element_type>;

		template <std::size_t N, std::size_t... I>
		consteval auto unique() -> bool
		{
			if constexpr (((I >= N) || ...))
				return false;
			std::array<bool, N> used{};
			for (auto i : Index<sizeof...(I)>{I...})
			{
				if (used.at(i))
					return false;
				used.at(i) = true;
			}
			return true;
		}
		template <std::size_t N, std::size_t... I>
		requires(unique<N, I...>())
		consteval auto free_axes()
		{
			Index<N - sizeof...(I)> axes{};
			std::size_t j = 0;
			for (std::size_t i = 0; i < N; ++i)
				if (((i != I) && ...))
					axes.at(j++) = i;
			return axes;
		}

		template <typename A, typename B, typename... P>
		concept Compatible =
			std::same_as<Coefficient<A>, Coefficient<B>> && ContractionCoefficient<Coefficient<A>> &&
			(unique<A::rank, P::left...>() && unique<B::rank, P::right...>()) &&
			(std::same_as<dual_t<typename A::template factor<P::left>>, typename B::template factor<P::right>> && ...);

		template <typename V, auto Free, std::size_t... I>
		auto remaining(std::index_sequence<I...>) -> ProductSpace<typename V::template factor<Free.at(I)>...>;
		template <typename V, auto Free>
		using Remaining = decltype(remaining<V, Free>(std::make_index_sequence<Free.size()>{}));

		template <typename A, typename B, typename... P>
		struct Plan
		{
			static constexpr auto left = free_axes<A::rank, P::left...>();
			static constexpr auto right = free_axes<B::rank, P::right...>();
			using T = Coefficient<A>;
			using Output = Value<T, Remaining<A, left>, Remaining<B, right>>;
			using Sum = Shape<A::shape_type::extents.at(P::left)...>;

			template <typename Term, typename Store>
			static constexpr void reduce(Term multiply, Store store) noexcept
			{
				detail::visit_indices(Output::shape_type::extents,
				                      [&](const auto& dest)
				                      {
										  Index<A::rank> x{};
										  Index<B::rank> y{};
										  std::size_t i = 0;
										  for (auto axis : left)
											  x.at(axis) = dest.at(i++);
										  for (auto axis : right)
											  y.at(axis) = dest.at(i++);
										  auto term = [&](const Index<Sum::rank>& index)
										  {
											  std::size_t j = 0;
											  ((x.at(P::left) = y.at(P::right) = index.at(j++)), ...);
											  return multiply(dest, x, y);
										  };
										  Index<Sum::rank> index{};
										  T result = term(index);
										  while (detail::advance_index<false>(index, Sum::extents))
											  result = result + term(index);
										  store(dest, result);
										  return true;
									  });
			}
			template <typename Out>
			static constexpr void evaluate(A a, B b, Out& output) noexcept
			{
				reduce(
					[&](const auto&, const auto& x, const auto& y)
					{
						return a.at(x) * b.at(y);
					},
					[&](const auto& i, T t)
					{
						output.at(i) = t;
					});
			}
		};
		template <typename A, typename B>
		[[nodiscard]] constexpr auto overlaps(A a, B b) noexcept -> bool
		{
			if (!std::is_constant_evaluated())
			{
				auto last = []<typename V>(V v)
				{
					auto index = V::shape_type::extents;
					for (auto& n : index)
						--n;
					return &v.at(index);
				};
				if (std::less<>{}(last(a), &b.at({})) || std::less<>{}(last(b), &a.at({})))
					return false;
			}
			// Interleaved subviews may occupy the same interval without sharing any element.
			bool shared = false;
			detail::visit_indices(A::shape_type::extents,
			                      [&](const auto& i)
			                      {
									  detail::visit_indices(B::shape_type::extents,
									                        [&](const auto& j)
									                        {
																shared = &a.at(i) == &b.at(j);
																return !shared;
															});
									  return !shared;
								  });
			return shared;
		}
	} // namespace contractions

	template <typename... P, typename L, typename R>
	requires contractions::Compatible<contractions::Reader<L>, contractions::Reader<R>, P...>
	[[nodiscard]] constexpr auto contract(const L& left, const R& right) noexcept
	{
		using Plan = contractions::Plan<contractions::Reader<L>, contractions::Reader<R>, P...>;
		typename Plan::Output result;
		Plan::evaluate(view(left), view(right), result);
		return result;
	}

	template <typename... P, typename L, typename R, typename Out>
	requires requires(const L& l, const R& r) {
		{
			view(std::declval<decltype(contract<P...>(l, r))&>())
		} -> std::same_as<Out>;
	}
	[[nodiscard]] constexpr auto contract_into(Out dest, const L& left, const R& right) noexcept
		-> std::expected<void, ViewError>
	{
		auto a = view(left);
		auto b = view(right);
		if (contractions::overlaps(dest, a) || contractions::overlaps(dest, b))
			return std::unexpected(ViewError::overlapping_elements);
		contractions::Plan<decltype(a), decltype(b), P...>::evaluate(a, b, dest);
		return {};
	}

	template <std::size_t I = 0, std::size_t J = 1, typename Arg, typename A = contractions::Reader<Arg>>
	requires(contractions::unique<A::rank, I, J>()) &&
	        std::same_as<dual_t<typename A::template factor<I>>, typename A::template factor<J>> &&
	        AdditiveCoefficient<contractions::Coefficient<A>>
	[[nodiscard]] constexpr auto trace(const Arg& arg) noexcept
	{
		constexpr auto axes = contractions::free_axes<A::rank, I, J>();
		using Result = Element<contractions::Remaining<A, axes>, contractions::Coefficient<A>>;
		Result result;
		const auto source = view(arg);
		detail::visit_indices(Result::shape_type::extents,
		                      [&](const auto& dest)
		                      {
								  Index<A::rank> x{};
								  for (std::size_t k = 0; k < axes.size(); ++k)
									  x.at(axes.at(k)) = dest.at(k);
								  auto sum = source.at(x);
								  for (std::size_t k = 1; k < A::shape_type::extents.at(I); ++k)
								  {
									  x.at(I) = x.at(J) = k;
									  sum = sum + source.at(x);
								  }
								  result.at(dest) = sum;
								  return true;
							  });
		return result;
	}
} // namespace almond::math::tensor
