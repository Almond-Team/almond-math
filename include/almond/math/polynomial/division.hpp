#pragma once
#include "almond/math/polynomial/arithmetic.hpp"

namespace almond::math::polynomial
{
	namespace algebra
	{
		template <class T>
		concept ScalarDivision = std::numeric_limits<T>::is_specialized && !std::numeric_limits<T>::is_integer &&
		                         requires(T a, T b) { T(a / b); };
		template <class T>
		concept RightDivision = ScalarDivision<T> || requires(T x) {
			{
				try_inverse(x)
			} -> std::same_as<std::expected<T, NumericError>>;
		};
		template <RightDivision T>
		auto right_quotient(const T& a, const T& b) -> std::expected<T, NumericError>
		{
			if constexpr (ScalarDivision<T>)
			{
				if constexpr (std::floating_point<T>)
					if (!std::isfinite(a) || !std::isfinite(b))
						return std::unexpected(NumericError::non_finite);
				if (b == T{})
					return std::unexpected(NumericError::zero_divisor);
				T result = a / b;
				if constexpr (std::floating_point<T>)
					if (!std::isfinite(result))
						return std::unexpected(NumericError::out_of_range);
				return result;
			}
			else
			{
				auto inverse = try_inverse(b);
				if (!inverse)
					return std::unexpected(inverse.error());
				return a * *inverse;
			}
		}
	} // namespace algebra

	template <class T>
	struct Division
	{
		DynamicPolynomial<T> quotient, remainder;
	};

	/// Right division, so that p = quotient * divisor + remainder.
	template <Power P, Power Q>
	requires Compatible<P, Q> && algebra::RightDivision<typename P::value_type>
	[[nodiscard]] auto divmod(const P& p, const Q& divisor)
		-> std::expected<Division<typename P::value_type>, NumericError>
	{
		using T = typename P::value_type;
		if (p.domain != divisor.domain || !p.domain.valid())
			return std::unexpected(NumericError::invalid_argument);
		auto d = degree(divisor);
		if (!d)
			return std::unexpected(NumericError::zero_divisor);
		const auto n = degree(p);
		const auto count = n ? *n + 1 : 0;
		const auto length = count > *d ? count - *d : 0;
		if (!length)
		{
			auto check = algebra::right_quotient(T{}, divisor[*d]);
			if (!check)
				return std::unexpected(check.error());
		}
		auto q = algebra::allocate<T>(length, p.domain), r = algebra::allocate<T>(count, p.domain);
		if (!q || !r)
			return std::unexpected(NumericError::out_of_range);
		for (std::size_t i = 0; i < count; ++i)
			(*r)[i] = p[i];
		for (auto k = length; k > 0; --k)
		{
			auto c = algebra::right_quotient((*r)[k - 1 + *d], divisor[*d]);
			if (!c)
				return std::unexpected(c.error());
			(*q)[k - 1] = *c;
			for (std::size_t j = 0; j < *d; ++j)
				(*r)[k - 1 + j] = (*r)[k - 1 + j] - *c * divisor[j];
		}
		r->coefficients.resize(std::min(count, *d));
		while (r->size() && r->coefficients.back() == T{})
			r->coefficients.pop_back();
		return Division<T>{std::move(*q), std::move(*r)};
	}

	template <Power P, Power Q>
	requires Compatible<P, Q>
	[[nodiscard]] auto compose(const P& outer, const Q& inner) -> Result<typename P::value_type>
	{
		using T = typename P::value_type;
		if (outer.domain != inner.domain || !outer.domain.valid())
			return std::unexpected(NumericError::invalid_argument);
		if (outer.size() > 1 && inner.size() > 1 &&
		    (outer.size() - 1) > (std::vector<T>{}.max_size() - 1) / (inner.size() - 1))
			return std::unexpected(NumericError::out_of_range);
		if (!outer.size())
			return algebra::allocate<T>(0, outer.domain);
		Result<T> r = DynamicPolynomial<T>{{outer[outer.size() - 1]}, outer.domain};
		for (auto n = outer.size() - 1; n > 0; --n)
		{
			if (!inner.size())
				(*r)[0] = outer[n - 1];
			else
			{
				r = multiply(*r, inner);
				if (!r)
					return r;
				(*r)[0] = (*r)[0] + outer[n - 1];
			}
		}
		return r;
	}
	template <Power P>
	[[nodiscard]] auto shift(const P& p, const typename P::value_type& delta)
	{
		using T = typename P::value_type;
		return compose(p, Polynomial<T, 1>{{delta, algebra::unit<T>()}, p.domain});
	}
} // namespace almond::math::polynomial
