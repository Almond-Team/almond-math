#include "almond/math/interop/exact.hpp"

namespace almond::math::exact
{
	auto evaluate(std::span<const Rational> coefficients, const Rational& x) -> Rational
	{
		Rational value{};
		for (auto i = coefficients.rbegin(); i != coefficients.rend(); ++i)
		{
			value *= x;
			value += *i;
		}
		return value;
	}

	auto import_integers(std::span<const BigInt> coefficients) -> Polynomial
	{
		Polynomial result;
		result.coefficients.assign(coefficients.begin(), coefficients.end());
		return result;
	}
	auto normalize(Polynomial p) -> Normalized
	{
		auto& c = p.coefficients;
		while (!c.empty() && !c.back())
			c.pop_back();
		if (c.empty())
			return {};
		BigInt common = 1, divisor = 0;
		for (const auto& x : c)
		{
			const BigInt d = denominator(x);
			common *= d / gcd(common, d);
			divisor = gcd(divisor, abs(numerator(x)));
		}
		if (c.back() < 0)
			divisor = -divisor;
		const Rational content{divisor, common};
		for (auto& x : c)
			x /= content;
		return {content, std::move(p)};
	}
	auto cauchy_bound(const Polynomial& p) -> std::optional<Rational>
	{
		auto n = polynomial::degree(p);
		if (!n)
			return {};
		Rational maximum{};
		for (std::size_t i = 0; i < *n; ++i)
		{
			Rational ratio = abs(p[i] / p[*n]);
			if (ratio > maximum)
				maximum = std::move(ratio);
		}
		return maximum + 2;
	}
	auto polynomial_gcd(Polynomial a, Polynomial b) -> Polynomial
	{
		a = normalize(std::move(a)).primitive;
		b = normalize(std::move(b)).primitive;
		while (b.size())
		{
			auto remainder = polynomial::divmod(a, b).value().remainder;
			a = std::move(b);
			b = normalize(std::move(remainder)).primitive;
		}
		return a;
	}
	namespace
	{
		auto quotient(const Polynomial& a, const Polynomial& b) -> Polynomial
		{
			auto division = polynomial::divmod(a, b).value();
			if (division.remainder.size())
				throw std::logic_error("Non-divisor in square-free factorization");
			return std::move(division.quotient);
		}
	} // namespace
	auto square_free(Polynomial p) -> Factorization
	{
		auto [content, primitive] = normalize(std::move(p));
		if (!content)
			return {};
		auto repeated = polynomial_gcd(primitive, polynomial::derivative(primitive).value());
		auto remaining = quotient(primitive, repeated);
		Factorization result{content, {}, remaining};
		for (std::size_t i = 1; remaining.size() > 1; ++i)
		{
			auto common = polynomial_gcd(remaining, repeated);
			auto factor = quotient(remaining, common);
			if (factor.size() > 1)
				result.factors.push_back({std::move(factor), i});
			repeated = quotient(repeated, common);
			remaining = std::move(common);
		}
		return result;
	}

	auto sturm(Polynomial p) -> Sturm
	{
		Sturm chain;
		p = normalize(std::move(p)).primitive;
		if (!p.size())
			return chain;
		auto next = polynomial::derivative(p).value();
		auto& terms = chain.terms;
		terms.push_back(std::move(p));
		while (next.size())
		{
			auto r = polynomial::divmod(terms.back(), next).value().remainder;
			terms.push_back(std::move(next));
			auto [content, primitive] = normalize(std::move(r));
			// Each new member is a positive multiple of the negative remainder.
			if (content > 0)
				for (auto& x : primitive.coefficients)
					x = -x;
			next = std::move(primitive);
		}
		return chain;
	}
	auto Sturm::root_at(const Rational& x) const -> bool
	{
		return !terms.empty() && !evaluate(terms.front().coefficients, x);
	}
	auto Sturm::variations(const Rational& x, Side side) const -> std::size_t
	{
		std::size_t result = 0;
		int previous = 0;
		for (std::size_t i = 0; i < terms.size(); ++i)
		{
			const auto value = evaluate(terms[i].coefficients, x);
			int sign = value > 0 ? 1 : value < 0 ? -1 : 0;
			if (!sign && i == 0 && terms.size() > 1)
			{
				const auto slope = evaluate(terms[1].coefficients, x);
				sign = (slope > 0 ? 1 : -1) * (side == Side::right ? 1 : -1);
			}
			if (!sign)
				continue;
			if (previous && sign != previous)
				++result;
			previous = sign;
		}
		return result;
	}
	auto Sturm::open_count(const Rational& a, const Rational& b) const -> std::size_t
	{
		if (a >= b)
			return 0;
		return variations(a, Side::right) - variations(b, Side::left);
	}
} // namespace almond::math::exact
