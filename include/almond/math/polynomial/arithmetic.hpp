#pragma once
#include "almond/math/polynomial/storage.hpp"

namespace almond::math::polynomial
{
	template <class P, class Q>
	concept Compatible = Power<P> && Power<Q> && std::same_as<typename P::value_type, typename Q::value_type>;
	template <class T>
	using Result = std::expected<DynamicPolynomial<T>, NumericError>;

	namespace algebra
	{
		template <class T>
		[[nodiscard]] auto allocate(std::size_t n, Domain interval) -> Result<T>
		{
			if (!interval.valid())
				return std::unexpected(NumericError::invalid_argument);
			if (n > std::vector<T>{}.max_size())
				return std::unexpected(NumericError::out_of_range);
			return DynamicPolynomial<T>{std::vector<T>(n), interval};
		}

		template <typename T>
		auto unit() -> T
		{
			if constexpr (UnitCoefficient<T>)
				return coefficient_traits<T>::one();
			else
				return T{1};
		}

		// The destination bounds the convolution. The variable is central even when the coefficients are not.
		template <class Out, class A, class B>
		constexpr void convolve(Out& out, const A& a, const B& b)
		{
			for (std::size_t n = 0; n < out.size(); ++n)
			{
				using T = std::remove_cvref_t<decltype(out[n])>;
				T sum{};
				const auto first = n < b.size() ? 0 : n + 1 - b.size();
				const auto end = std::min(n + 1, a.size());
				for (auto i = first; i < end; ++i)
					sum = sum + a[i] * b[n - i];
				out[n] = std::move(sum);
			}
		}
		template <Power P, Power Q, class F>
		requires Compatible<P, Q>
		auto combine(const P& a, const Q& b, F op) -> Result<typename P::value_type>
		{
			using T = typename P::value_type;
			if (a.domain != b.domain)
				return std::unexpected(NumericError::invalid_argument);
			auto result = allocate<T>(std::max(a.size(), b.size()), a.domain);
			if (!result)
				return result;
			const T zero{};
			for (std::size_t i = 0; i < result->size(); ++i)
				(*result)[i] = op(i < a.size() ? a[i] : zero, i < b.size() ? b[i] : zero);
			return result;
		}
	} // namespace algebra

	template <Power P, Power Q>
	requires Compatible<P, Q>
	[[nodiscard]] auto add(const P& a, const Q& b)
	{
		return algebra::combine(a, b,
		                        [](const auto& x, const auto& y) -> typename P::value_type
		                        {
									return x + y;
								});
	}
	template <Power P, Power Q>
	requires Compatible<P, Q>
	[[nodiscard]] auto subtract(const P& a, const Q& b)
	{
		return algebra::combine(a, b,
		                        [](const auto& x, const auto& y) -> typename P::value_type
		                        {
									return x - y;
								});
	}
	template <Power P, class S>
	[[nodiscard]] auto scale(const P& p, const S& factor) -> Result<typename P::value_type>
	{
		auto r = algebra::allocate<typename P::value_type>(p.size(), p.domain);
		if (r)
			for (std::size_t i = 0; i < p.size(); ++i)
				(*r)[i] = p[i] * factor;
		return r;
	}
	template <Power P, Power Q>
	requires Compatible<P, Q>
	[[nodiscard]] auto multiply(const P& a, const Q& b) -> Result<typename P::value_type>
	{
		using T = typename P::value_type;
		if (a.domain != b.domain)
			return std::unexpected(NumericError::invalid_argument);
		if (!a.size() || !b.size())
			return algebra::allocate<T>(0, a.domain);
		if (a.size() > std::numeric_limits<std::size_t>::max() - (b.size() - 1))
			return std::unexpected(NumericError::out_of_range);
		auto r = algebra::allocate<T>(a.size() + (b.size() - 1), a.domain);
		if (r)
			algebra::convolve(*r, a, b);
		return r;
	}
	template <Power P, std::integral I>
	[[nodiscard]] auto power(const P& p, I n) -> Result<typename P::value_type>
	{
		using T = typename P::value_type;
		if (!p.domain.valid() || !std::in_range<std::size_t>(n))
			return std::unexpected(NumericError::invalid_argument);
		auto k = static_cast<std::size_t>(n);
		const auto one = algebra::unit<T>();
		if (p.size() > 1 && k > (std::vector<T>{}.max_size() - 1) / (p.size() - 1))
			return std::unexpected(NumericError::out_of_range);
		Result<T> result = DynamicPolynomial<T>{{one}, p.domain};
		if (!k)
			return result;
		auto base = scale(p, one);
		while (k)
		{
			if (!base)
				return base;
			if (k & 1U)
			{
				result = multiply(*result, *base);
				if (!result)
					return result;
			}
			k >>= 1;
			if (k)
				base = multiply(*base, *base);
		}
		return result;
	}
} // namespace almond::math::polynomial
