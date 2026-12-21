#pragma once
#include "almond/math/numbers/expansion/expansion.hpp"
#include "almond/math/polynomial/basis.hpp"

namespace almond::math::polynomial
{
	template <class P>
	concept Bernstein = RealPolynomial<P> && P::basis == Basis::bernstein;
	template <typename T>
	using Controls = DynamicPolynomial<T, Basis::bernstein>;

	namespace bernstein
	{
		template <Bernstein P>
		auto normalized(const P& p, typename P::value_type x) -> std::expected<typename P::value_type, NumericError>
		{
			using T = typename P::value_type;
			const auto axis = conversion::parameter<Basis::bernstein, T>(p.domain);
			if (!axis)
				return std::unexpected(axis.error());
			if (!std::isfinite(x))
				return std::unexpected(NumericError::non_finite);
			if (!p.size() || x < T(p.domain.lower) || x > T(p.domain.upper))
				return std::unexpected(NumericError::invalid_argument);
			for (std::size_t k = 0; k < p.size(); ++k)
				if (!std::isfinite(p[k]))
					return std::unexpected(NumericError::non_finite);
			return (x - axis->origin) / axis->scale;
		}
		template <Bernstein P>
		auto triangle(const P& p, typename P::value_type t, std::span<typename P::value_type> work, auto save)
		{
			for (std::size_t i = 0; i < p.size(); ++i)
				work[i] = p[i];
			for (auto n = p.size(); n > 0; --n)
			{
				save(p.size() - n, work[0], work[n - 1]);
				for (std::size_t j = 1; j < n; ++j)
					work[j - 1] = std::lerp(work[j - 1], work[j], t);
			}
			return work[0];
		}

		// Check n*b_i = i*a_(i-1) + (n-i)*a_i without rounding the weighted sum to a control.
		inline auto matches(std::size_t n, std::size_t i, double b, double left, double right) -> bool
		{
			if (n > (1ULL << 53))
				return false;
			using E = numbers::expansion::Expansion<double, 6>;
			const auto product = [](double x, double y)
			{
				return E{}.add(x).and_then(
					[&](auto v)
					{
						return v.scale(y);
					});
			};
			auto a = product(double(n), -b), l = product(double(i), left), r = product(double(n - i), right);
			if (!a || !l || !r)
				return false;
			auto sum = a->add(*l);
			if (!sum)
				return false;
			auto residual = sum->add(*r);
			return residual && residual->sign() == 0;
		}
	} // namespace bernstein

	template <Bernstein P>
	[[nodiscard]] auto de_casteljau(const P& p, typename P::value_type x, std::span<typename P::value_type> scratch)
		-> std::expected<typename P::value_type, NumericError>
	{
		auto t = bernstein::normalized(p, x);
		if (!t)
			return std::unexpected(t.error());
		if (scratch.size() < p.size())
			return std::unexpected(NumericError::out_of_range);
		return bernstein::triangle(p, *t, scratch, [](auto, auto, auto) {});
	}
	template <Bernstein P>
	[[nodiscard]] auto split(const P& p, typename P::value_type x)
		-> std::expected<std::pair<Controls<typename P::value_type>, Controls<typename P::value_type>>, NumericError>
	{
		using T = typename P::value_type;
		auto t = bernstein::normalized(p, x);
		if (!t)
			return std::unexpected(t.error());
		if (*t <= 0 || *t >= 1)
			return std::unexpected(NumericError::invalid_argument);
		Controls<T> left{std::vector<T>(p.size()), {p.domain.lower, x}},
			right{std::vector<T>(p.size()), {x, p.domain.upper}};
		std::vector<T> work(p.size());
		bernstein::triangle(p, *t, work,
		                    [&](std::size_t k, T a, T b)
		                    {
								left[k] = a;
								right[p.size() - 1 - k] = b;
							});
		return std::pair{std::move(left), std::move(right)};
	}
	template <Bernstein P>
	[[nodiscard]] auto elevate(const P& p) -> std::expected<Controls<typename P::value_type>, NumericError>
	{
		using T = typename P::value_type;
		auto ok = bernstein::normalized(p, T(p.domain.lower));
		if (!ok)
			return std::unexpected(ok.error());
		auto n = p.size();
		if (n >= std::vector<T>{}.max_size())
			return std::unexpected(NumericError::out_of_range);
		Controls<T> out{std::vector<T>(n + 1), p.domain};
		out[0] = p[0];
		out[n] = p[n - 1];
		for (std::size_t i = 1; i < n; ++i)
			out[i] = std::lerp(p[i], p[i - 1], T(i) / T(n));
		return out;
	}

	template <Bernstein P>
	[[nodiscard]] auto reduce_exact(const P& p) -> std::expected<Controls<typename P::value_type>, NumericError>
	{
		using T = typename P::value_type;
		auto ok = bernstein::normalized(p, T(p.domain.lower));
		if (!ok)
			return std::unexpected(ok.error());
		auto preserved = convert<Basis::bernstein>(p);
		if (!preserved)
			return preserved;
		auto& current = preserved->coefficients;
		while (current.size() > 1)
		{
			const auto n = current.size() - 1;
			std::vector<T> lower(n);
			lower[0] = current[0];
			for (std::size_t i = 1; i < n; ++i)
			{
				lower[i] = (T(n) * current[i] - T(i) * lower[i - 1]) / T(n - i);
				if (!bernstein::matches(n, i, current[i], lower[i - 1], lower[i]))
					return preserved;
			}
			if (lower.back() != current.back())
				break;
			current = std::move(lower);
		}
		return preserved;
	}
} // namespace almond::math::polynomial
