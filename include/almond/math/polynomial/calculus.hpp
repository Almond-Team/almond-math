#pragma once
#include "almond/math/polynomial/division.hpp"
#include "almond/math/polynomial/evaluate.hpp"
namespace almond::math::polynomial
{
	namespace algebra
	{
		template <class T>
		auto times(T x, std::size_t n) -> T
		{
			if constexpr (ScalarDivision<T> || std::integral<T>)
				return x * static_cast<T>(n);
			else
			{
				T sum{};
				while (n)
				{
					if (n & 1U)
						sum = sum + x;
					n >>= 1U;
					if (n)
						x = x + x;
				}
				return sum;
			}
		}
		template <class T>
		requires(ScalarDivision<T> || AverageCoefficient<T>)
		auto fraction(const T& x, std::size_t n) -> T
		{
			if constexpr (AverageCoefficient<T>)
				return coefficient_traits<T>::divide_by_count(x, n);
			else
				return x / static_cast<T>(n);
		}
	} // namespace algebra

	template <Power P>
	[[nodiscard]] auto derivative(const P& p, std::size_t order = 1) -> Result<typename P::value_type>
	{
		auto r = algebra::allocate<typename P::value_type>(p.size() > order ? p.size() - order : 0, p.domain);
		if (!r)
			return r;
		for (std::size_t i = 0; i < r->size(); ++i)
		{
			auto term = p[i + order];
			for (std::size_t k = 0; k < order; ++k)
				term = algebra::times(term, i + order - k);
			(*r)[i] = std::move(term);
		}
		return r;
	}
	template <Power P>
	requires(algebra::ScalarDivision<typename P::value_type> || AverageCoefficient<typename P::value_type>)
	[[nodiscard]] auto primitive(const P& p, const typename P::value_type& constant) -> Result<typename P::value_type>
	{
		if (p.size() == std::numeric_limits<std::size_t>::max())
			return std::unexpected(NumericError::out_of_range);
		auto r = algebra::allocate<typename P::value_type>(p.size() + 1, p.domain);
		if (!r)
			return r;
		(*r)[0] = constant;
		for (std::size_t i = 0; i < p.size(); ++i)
			(*r)[i + 1] = algebra::fraction(p[i], i + 1);
		return r;
	}
	template <Power P, class X>
	requires requires(const P& p, X x, typename P::value_type y) {
		primitive(p, y);
		y = y * x + y;
	}
	[[nodiscard]] auto integral(const P& p, const X& a, const X& b)
		-> std::expected<typename P::value_type, NumericError>
	{
		using Y = typename P::value_type;
		auto antiderivative = primitive(p, Y{});
		if (!antiderivative)
			return std::unexpected(antiderivative.error());
		Y answer = horner(*antiderivative, b) - horner(*antiderivative, a);
		if constexpr (std::floating_point<Y>)
			if (!std::isfinite(answer))
				return std::unexpected(NumericError::out_of_range);
		return answer;
	}
} // namespace almond::math::polynomial
