#pragma once
#include "almond/math/numbers/interval_arithmetic.hpp"
#include "almond/math/polynomial/basis.hpp"
#include "almond/math/polynomial/calculus.hpp"

namespace almond::math::polynomial
{
	enum class RationalError
	{
		domain,
		non_finite,
		zero_denominator,
		pole,
		removable,
		uncertain,
		out_of_range
	};
	enum class ExtensionPolicy
	{
		exclude,
		extend_removable
	};
	template <algebra::ScalarDivision T>
	struct RationalFunction
	{
		DynamicPolynomial<T> numerator, denominator;
	};

	template <Power P>
	requires RealPolynomial<P>
	[[nodiscard]] auto enclose(const P& p, numbers::Interval<typename P::value_type> x)
		-> interval::Result<typename P::value_type>
	{
		using T = typename P::value_type;
		using I = numbers::Interval<T>;
		auto result = I::point(T{});
		for (auto k = p.size(); k > 0; --k)
		{
			auto product = interval::multiply(*result, x);
			auto c = I::point(p[k - 1]);
			if (!product || !c)
				return std::unexpected(!product ? product.error() : c.error());
			result = interval::add(*product, *c);
			if (!result)
				return result;
		}
		return result;
	}
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto evaluate(const RationalFunction<T>& f, numbers::Interval<T> x)
		-> std::expected<numbers::Interval<T>, RationalError>
	{
		const auto domain = f.numerator.domain;
		if (!domain.valid() || domain != f.denominator.domain || !x.bounded() || x.lower() < domain.lower ||
		    x.upper() > domain.upper)
			return std::unexpected(RationalError::domain);
		if (!degree(f.denominator))
			return std::unexpected(RationalError::zero_denominator);
		auto a = enclose(f.numerator, x), b = enclose(f.denominator, x);
		if (!a || !b)
			return std::unexpected(RationalError::uncertain);
		if (b->contains(0))
			return std::unexpected(RationalError::uncertain);
		auto r = interval::divide(*a, *b);
		if (!r)
			return std::unexpected(RationalError::uncertain);
		return *r;
	}

	template <algebra::ScalarDivision T>
	[[nodiscard]] auto evaluate(const RationalFunction<T>& f, const std::type_identity_t<T>& x,
	                            ExtensionPolicy policy = ExtensionPolicy::exclude) -> std::expected<T, RationalError>
	{
		const auto d = f.numerator.domain;
		if constexpr (std::floating_point<T>)
		{
			if (!std::isfinite(x))
				return std::unexpected(RationalError::non_finite);
			for (const auto* part : {&f.numerator, &f.denominator})
				for (const auto a : part->coefficients)
					if (!std::isfinite(a))
						return std::unexpected(RationalError::non_finite);
		}
		if (!d.valid() || d != f.denominator.domain || x < T(d.lower) || x > T(d.upper))
			return std::unexpected(RationalError::domain);
		if (!degree(f.denominator))
			return std::unexpected(RationalError::zero_denominator);
		const T numerator = horner(f.numerator, x), denominator = horner(f.denominator, x);
		if constexpr (std::floating_point<T>)
		{
			auto bound = enclose(f.denominator, *numbers::Interval<T>::point(x));
			if (!bound || bound->contains(T{}))
				return std::unexpected(RationalError::uncertain);
		}
		if (denominator != T{})
		{
			T result = numerator / denominator;
			if constexpr (std::floating_point<T>)
				if (!std::isfinite(numerator) || !std::isfinite(denominator) || !std::isfinite(result))
					return std::unexpected(RationalError::out_of_range);
			return result;
		}
		if constexpr (std::numeric_limits<T>::is_exact)
		{
			if (numerator != T{})
				return std::unexpected(RationalError::pole);
			Polynomial<T, 1> linear{{-x, T{1}}, d};
			auto a = divmod(f.numerator, linear), b = divmod(f.denominator, linear);
			while (a && b && !degree(a->remainder) && !degree(b->remainder))
			{
				T q = horner(b->quotient, x), p = horner(a->quotient, x);
				if (q != T{})
				{
					if (policy == ExtensionPolicy::exclude)
						return std::unexpected(RationalError::removable);
					return T(p / q);
				}
				if (p != T{})
					return std::unexpected(RationalError::pole);
				a = divmod(a->quotient, linear);
				b = divmod(b->quotient, linear);
			}
		}
		return std::unexpected(RationalError::uncertain);
	}
} // namespace almond::math::polynomial
