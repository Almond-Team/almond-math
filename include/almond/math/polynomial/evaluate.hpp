#pragma once
#include "almond/math/core/conversion.hpp"
#include "almond/math/polynomial/storage.hpp"

namespace almond::math::polynomial
{
	enum class Fusion
	{
		ordinary,
		fused
	};
	namespace algebra
	{
		template <Fusion M, class Y, class X>
		constexpr auto step(const Y& a, const X& x, const Y& b) -> Y
		{
			if constexpr (detail::is_element<Y>)
			{
				Y result;
				detail::visit_indices(Y::shape_type::extents,
				                      [&](auto index)
				                      {
										  result.at(index) = step<M>(a.at(index), x, b.at(index));
										  return true;
									  });
				return result;
			}
			else if constexpr (M == Fusion::fused)
				return std::fma(a, x, b);
			else
				return a * x + b;
		}
		template <Fusion M, class P, typename X>
		constexpr auto horner_impl(const P& p, const X& x) -> typename P::value_type
		{
			using Y = typename P::value_type;
			if (!p.size())
				return Y{};
			Y y = p[p.size() - 1];
			for (auto k = p.size() - 1; k > 0; --k)
				y = step<M>(y, x, p[k - 1]);
			return y;
		}
	} // namespace algebra

	template <class P, class X, Fusion M>
	concept Evaluable =
		Power<P> && !detail::is_element<X> && requires(detail::coefficient_type_t<typename P::value_type> a, X x) {
			a = a * x + a;
			requires(M == Fusion::ordinary || (std::floating_point<X> && std::same_as<X, decltype(a)>));
		};
	template <Fusion M = Fusion::ordinary, Power P, class X>
	requires Evaluable<P, X, M>
	[[nodiscard]] constexpr auto horner(const P& p, const X& x) -> typename P::value_type
	{
		return algebra::horner_impl<M>(p, x);
	}
	template <std::size_t K, Fusion M = Fusion::ordinary, Power P, class X>
	requires Evaluable<P, X, M> && (K < std::numeric_limits<std::size_t>::max())
	[[nodiscard]] auto derivatives(const P& p, const X& x)
	{
		using T = typename P::value_type;
		std::array<T, K + 1> values{};
		if (!p.size())
			return values;
		values[0] = p[p.size() - 1];
		for (auto n = p.size() - 1; n > 0; --n)
		{
			for (auto j = std::min(K, p.size() - n); j > 0; --j)
			{
				T term = values[j - 1];
				if constexpr (K > 1)
					term = algebra::step<Fusion::ordinary>(term, static_cast<X>(j), T{});
				values[j] = algebra::step<M>(values[j], x, term);
			}
			values[0] = algebra::step<M>(values[0], x, p[n - 1]);
		}
		return values;
	}
	template <Fusion M = Fusion::ordinary, Power P, class X>
	requires Evaluable<P, X, M>
	[[nodiscard]] auto value_derivative(const P& p, const X& x)
	{
		return derivatives<1, M>(p, x);
	}

	/// The scratch span must be disjoint from the source. It holds ceil(size/2) values.
	template <Fusion M = Fusion::ordinary, Power P, class X>
	requires Evaluable<P, X, M>
	[[nodiscard]] auto estrin(const P& p, X x, std::span<typename P::value_type> scratch)
		-> std::expected<typename P::value_type, NumericError>
	{
		using Y = typename P::value_type;
		if (!p.size())
			return Y{};
		auto n = p.size();
		if (n / 2 + n % 2 > scratch.size())
			return std::unexpected(NumericError::out_of_range);
		auto pairs = [&](const auto& data)
		{
			for (std::size_t k = 0; k < n / 2; ++k)
				scratch[k] = algebra::step<M>(data[2 * k + 1], x, data[2 * k]);
			if (n % 2)
				scratch[n / 2] = data[n - 1];
			n = n / 2 + n % 2;
		};
		pairs(p);
		while (n > 1)
		{
			x = x * x;
			pairs(scratch);
		}
		return scratch[0];
	}
	template <Fusion M = Fusion::ordinary, typename T, std::size_t D, class X>
	requires Evaluable<Polynomial<T, D>, X, M>
	[[nodiscard]] auto estrin(const Polynomial<T, D>& p, X x) -> T
	{
		std::array<T, D / 2 + 1> scratch{};
		return *estrin<M>(p, x, scratch);
	}
	template <Fusion M = Fusion::ordinary, Power P, typename S, typename X>
	requires Evaluable<P, X, M> && std::same_as<X, typename P::value_type>
	[[nodiscard]] auto componentwise(const P& p, const Element<S, X>& x) -> Element<S, X>
	{
		return numeric::map_coefficients(x,
		                                 [&](X v, std::size_t)
		                                 {
											 return horner<M>(p, v);
										 });
	}
} // namespace almond::math::polynomial
