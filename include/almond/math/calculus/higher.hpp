#pragma once

#include "almond/math/calculus/forward.hpp"
#include "almond/math/calculus/smooth.hpp"

namespace almond::math::calculus
{
	namespace ad
	{
		template <typename F, typename... X>
		auto lift_each(const Arguments<X...>& p, F lift)
		{
			std::size_t offset = 0;
			auto next = [&]<typename V>(const V& v)
			{
				auto r = map(v,
				             [&](auto x, std::size_t i)
				             {
								 return lift(x, offset + i);
							 });
				offset += width<V>();
				return r;
			};
			return std::apply(
				[&](const auto&... x)
				{
					return std::tuple{next(x)...};
				},
				p.values);
		}
		template <typename... X>
		auto flatten(const Direction<X...>& v)
		{
			using T = detail::coefficient_type_t<std::tuple_element_t<0, std::tuple<X...>>>;
			std::array<T, (width<X>() + ...)> result{};
			std::size_t k = 0;
			auto append = [&]<typename V>(const V& x)
			{
				for (std::size_t i = 0; i < width<V>(); ++i)
					result[k++] = entry(x, i);
			};
			std::apply(
				[&](const auto&... args)
				{
					(append(args), ...);
				},
				v.values);
			return result;
		}
		template <std::size_t K, typename T, std::size_t N>
		auto nested(T x, std::size_t i, const std::array<std::size_t, N>& sequence)
		{
			if constexpr (K == 0)
				return x;
			else
			{
				auto previous = nested<K - 1>(x, i, sequence);
				using B = decltype(previous);
				return numbers::Dual<B>{previous, i == sequence[K - 1] ? coefficient_traits<B>::one() : B{}};
			}
		}
		template <std::size_t N, typename V>
		auto extract(const V& y)
		{
			if constexpr (N == 0)
				return y;
			else
				return extract<N - 1>(lane(y, 0));
		}
	} // namespace ad
	/// A complete sequence of logical input indices, including all repetitions.
	template <typename F, typename... X, std::size_t N>
	requires(N > 0)
	auto partial(F&& f, const Arguments<X...>& p, const std::array<std::size_t, N>& sequence)
	{
		for (auto i : sequence)
			if (i >= (ad::width<X>() + ...))
				throw std::out_of_range("Partial index");
		auto args = ad::lift_each(p,
		                          [&](auto x, auto i)
		                          {
									  return ad::nested<N>(x, i, sequence);
								  });
		return ad::extract<N>(std::apply(f, args));
	}
	template <std::size_t... Indices, typename F, typename... X>
	requires(sizeof...(Indices) > 0)
	auto partial(F&& f, const Arguments<X...>& p)
	{
		return partial(f, p, std::array<std::size_t, sizeof...(Indices)>{Indices...});
	}
	template <typename F, typename... X>
	auto mixed(F&& f, const Arguments<X...>& p, const Direction<X...>& u, const Direction<X...>& v,
	           const Direction<X...>& r)
	{
		auto a = ad::flatten(u), b = ad::flatten(v), c = ad::flatten(r);
		auto args = ad::lift_each(p,
		                          [&](auto x, auto i)
		                          {
									  using D = numbers::Dual<decltype(x)>;
									  return numbers::Dual<D>{D{x, a[i]}, D{b[i], c[i]}};
								  });
		return ad::extract<2>(std::apply(f, args));
	}
	template <typename F, typename... X>
	auto bilinear(F&& f, const Arguments<X...>& p, const Direction<X...>& u, const Direction<X...>& v)
	{
		return mixed(f, p, u, v, Direction<X...>{});
	}
} // namespace almond::math::calculus

namespace almond::math::calculus
{
	template <typename F, typename... X>
	auto hessian(F&& f, const Arguments<X...>& p, const Selection& selection = {})
	{
		using T = decltype(partial<0, 0>(f, p));
		using Result = std::expected<std::vector<std::vector<T>>, SelectionError>;
		auto ids = selected(p, selection);
		if (!ids)
			return Result{std::unexpected(ids.error())};
		Result result;
		for (auto i : *ids)
		{
			auto& row = result->emplace_back();
			for (auto j : *ids)
				row.push_back(partial(f, p, std::array{i, j}));
		}
		return result;
	}
} // namespace almond::math::calculus
