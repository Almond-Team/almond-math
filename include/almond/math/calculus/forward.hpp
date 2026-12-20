#pragma once

#include <functional>

#include "almond/math/calculus/jet.hpp"
#include "almond/math/calculus/selection.hpp"

namespace almond::math::calculus
{
	namespace ad
	{
		template <std::size_t N, typename F, typename... X, typename Seed>
		auto forward(F&& f, const Arguments<X...>& point, Seed seed)
		{
			std::size_t offset = 0;
			const auto lift = [&](const auto& x)
			{
				auto value = map(x,
				                 [&](auto v, std::size_t index)
				                 {
									 Jet<decltype(v), N> j{v};
									 for (std::size_t k = 0; k < N; ++k)
										 tangent(j, k) = seed(offset + index, k);
									 return j;
								 });
				offset += width<std::remove_cvref_t<decltype(x)>>();
				return value;
			};
			// Braced tuple initialization sequences the independent argument positions.
			auto inputs = std::apply(
				[&](const auto&... x)
				{
					return std::tuple{lift(x)...};
				},
				point.values);
			return std::apply(std::forward<F>(f), inputs);
		}
		template <typename Y>
		auto primal(const Y& y)
		{
			return map(y,
			           [](auto x, std::size_t)
			           {
						   if constexpr (numbers::FirstOrder<decltype(x)>)
							   return x.real;
						   else
							   return x;
					   });
		}
		template <typename Y>
		auto lane(const Y& y, std::size_t k)
		{
			return map(y,
			           [&](auto x, std::size_t)
			           {
						   if constexpr (numbers::FirstOrder<decltype(x)>)
							   return tangent(x, k);
						   else
							   return decltype(x){};
					   });
		}
	} // namespace ad
	template <typename Y>
	struct DifferentialValue
	{
		Y value, derivative;
	};
	template <typename Y>
	struct Columns
	{
		Y value;
		std::vector<Y> columns;
		std::size_t passes{};
	};

	template <typename F, typename... X>
	[[nodiscard]] auto jvp(F&& f, const Arguments<X...>& point, const Direction<X...>& direction)
	{
		using T = detail::coefficient_type_t<std::tuple_element_t<0, std::tuple<X...>>>;
		static_assert((std::same_as<T, detail::coefficient_type_t<X>> && ...));
		std::array<T, (ad::width<X>() + ...)> seeds{};
		std::size_t i = 0;
		const auto append = [&]<typename V>(const V& v)
		{
			for (std::size_t k = 0; k < ad::width<V>(); ++k)
				seeds.at(i++) = ad::entry(v, k);
		};
		std::apply(
			[&](const auto&... args)
			{
				(append(args), ...);
			},
			direction.values);
		auto output = ad::forward<1>(f, point,
		                             [&](std::size_t j, std::size_t)
		                             {
										 return seeds.at(j);
									 });
		return DifferentialValue{ad::primal(output), ad::lane(output, 0)};
	}
	template <std::size_t N = 1, typename F, typename... X>
	requires(N > 0)
	[[nodiscard]] auto value_and_jacobian(F&& f, const Arguments<X...>& point, const Selection& selection = {})
	{
		auto indices = selected(point, selection);
		const auto pass = [&](std::size_t base)
		{
			return ad::forward<N>(f, point,
			                      [&](std::size_t index, std::size_t k)
			                      {
									  return base + k < indices->size() && indices->at(base + k) == index ? 1 : 0;
								  });
		};
		using Y = decltype(ad::primal(pass(0)));
		std::expected<Columns<Y>, SelectionError> result;
		if (!indices)
			return decltype(result){std::unexpected(indices.error())};
		for (std::size_t first = 0; first < indices->size(); first += N)
		{
			auto output = pass(first);
			if (first == 0)
				result->value = ad::primal(output);
			++result->passes;
			for (std::size_t lane = 0; lane < N && first + lane < indices->size(); ++lane)
				result->columns.push_back(ad::lane(output, lane));
		}
		return result;
	}
} // namespace almond::math::calculus
