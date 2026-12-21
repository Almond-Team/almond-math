#pragma once
#include "almond/math/polynomial/basis.hpp"
namespace almond::math::polynomial
{
	template <class P>
	concept Chebyshev = RealPolynomial<P> && P::basis == Basis::chebyshev;
	template <typename T>
	using ChebyshevSeries = DynamicPolynomial<T, Basis::chebyshev>;

	template <Chebyshev P>
	[[nodiscard]] auto clenshaw(const P& p, typename P::value_type x)
		-> std::expected<typename P::value_type, NumericError>
	{
		using T = typename P::value_type;
		const auto axis = conversion::parameter<Basis::chebyshev, T>(p.domain);
		if (!axis)
			return std::unexpected(axis.error());
		if (!std::isfinite(x))
			return std::unexpected(NumericError::non_finite);
		if (!p.size())
			return T{};
		const T t = (x - axis->origin) / axis->scale;
		T first{}, second{};
		for (auto k = p.size() - 1; k > 0; --k)
		{
			const T b = 2 * t * first - second + p[k];
			second = first;
			first = b;
		}
		const auto answer = t * first - second + p[0];
		if (!std::isfinite(answer))
			return std::unexpected(NumericError::out_of_range);
		return answer;
	}
	template <Chebyshev P>
	[[nodiscard]] auto derivative(const P& p) -> std::expected<ChebyshevSeries<typename P::value_type>, NumericError>
	{
		using T = typename P::value_type;
		const auto axis = conversion::parameter<Basis::chebyshev, T>(p.domain);
		if (!axis)
			return std::unexpected(axis.error());
		const auto n = p.size() ? p.size() - 1 : 0;
		ChebyshevSeries<T> d{std::vector<T>(std::max(n, std::size_t{1})), p.domain};
		for (auto k = n; k > 0; --k)
			d[k - 1] = 2 * T(k) * p[k] + (k + 1 < n ? d[k + 1] : 0);
		d[0] /= 2;
		for (auto& c : d.coefficients)
		{
			c /= axis->scale;
			if (!std::isfinite(c))
				return std::unexpected(NumericError::out_of_range);
		}
		return d;
	}

	/// Fix the additive constant by the value at the left endpoint.
	template <Chebyshev P>
	[[nodiscard]] auto primitive(const P& p, typename P::value_type left)
		-> std::expected<ChebyshevSeries<typename P::value_type>, NumericError>
	{
		using T = typename P::value_type;
		const auto axis = conversion::parameter<Basis::chebyshev, T>(p.domain);
		if (!axis)
			return std::unexpected(axis.error());
		if (p.size() >= std::vector<T>{}.max_size())
			return std::unexpected(NumericError::out_of_range);
		ChebyshevSeries<T> r{std::vector<T>(p.size() + 1), p.domain};
		if (p.size())
			r[1] = axis->scale * p[0];
		if (p.size() > 1)
			r[2] = axis->scale * p[1] / 4;
		for (std::size_t k = 2; k < p.size(); ++k)
		{
			r[k + 1] += axis->scale * p[k] / (2 * T(k + 1));
			r[k - 1] -= axis->scale * p[k] / (2 * T(k - 1));
		}
		r[0] = left;
		for (std::size_t k = 1; k < r.size(); ++k)
			r[0] += k % 2 ? r[k] : -r[k];
		if (!std::isfinite(r[0]))
			return std::unexpected(NumericError::out_of_range);
		return r;
	}

	template <Chebyshev P>
	[[nodiscard]] auto integral(const P& p, typename P::value_type a, typename P::value_type b)
		-> std::expected<typename P::value_type, NumericError>
	{
		auto r = primitive(p, 0);
		if (!r)
			return std::unexpected(r.error());
		const auto lo = clenshaw(*r, a), hi = clenshaw(*r, b);
		if (!lo || !hi)
			return std::unexpected(!lo ? lo.error() : hi.error());
		if (!std::isfinite(*hi - *lo))
			return std::unexpected(NumericError::out_of_range);
		return *hi - *lo;
	}
} // namespace almond::math::polynomial
