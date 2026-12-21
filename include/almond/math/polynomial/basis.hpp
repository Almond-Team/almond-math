#pragma once
#include <numeric>

#include "almond/math/polynomial/storage.hpp"

namespace almond::math::polynomial
{
	template <class P>
	concept RealPolynomial = Univariate<P> && detail::SupportedCoefficient<typename P::value_type>;

	namespace conversion
	{
		template <typename T>
		struct Parameter
		{
			T origin, scale;
		};
		template <Basis B, typename T>
		auto parameter(Domain d) -> std::expected<Parameter<T>, NumericError>
		{
			if (!d.valid())
				return std::unexpected(NumericError::invalid_argument);
			auto lo = static_cast<T>(d.lower), hi = static_cast<T>(d.upper);
			if (!std::isfinite(lo) || !std::isfinite(hi) || !(lo < hi))
				return std::unexpected(NumericError::out_of_range);
			if constexpr (B == Basis::power)
				return Parameter<T>{0, 1};
			if constexpr (B == Basis::bernstein)
			{
				if (!std::isfinite(hi - lo))
					return std::unexpected(NumericError::out_of_range);
				return Parameter<T>{lo, hi - lo};
			}
			T half = std::isfinite(hi - lo) ? (hi - lo) / 2 : hi / 2 - lo / 2;
			if (!(half > 0))
				return std::unexpected(NumericError::out_of_range);
			return Parameter<T>{std::midpoint(lo, hi), half};
		}

		// Local power coefficients in the parameter belonging to the source basis.
		template <RealPolynomial P>
		auto unpack(const P& p)
		{
			using T = typename P::value_type;
			const auto n = p.size();
			std::vector<T> c(n);
			if constexpr (P::basis == Basis::power)
			{
				for (std::size_t k = 0; k < n; ++k)
					c[k] = p[k];
			}
			else if constexpr (P::basis == Basis::bernstein)
			{
				std::vector<T> differences(n);
				for (std::size_t i = 0; i < n; ++i)
					differences[i] = p[i];
				T binomial = 1;
				for (std::size_t k = 0; k < n; ++k)
				{
					c[k] = binomial * differences[0];
					for (std::size_t j = 1; j < n - k; ++j)
						differences[j - 1] = differences[j] - differences[j - 1];
					binomial *= T(n - 1 - k) / T(k + 1);
				}
			}
			else
			{
				std::vector<T> previous(n), current(n);
				current[0] = 1;
				for (std::size_t k = 0; k < n; ++k)
				{
					for (std::size_t j = 0; j <= k; ++j)
						c[j] += p[k] * current[j];
					if (k + 1 == n)
						break;
					for (std::size_t j = 1; j <= k + 1; ++j)
						previous[j] = (k ? T{2} : T{1}) * current[j - 1] - previous[j];
					previous[0] = -previous[0];
					previous.swap(current);
				}
			}
			return c;
		}
		template <Basis B, typename T>
		auto pack(const std::vector<T>& c)
		{
			const auto n = c.size();
			std::vector<T> out(n);
			if constexpr (B == Basis::power)
				return c;
			if constexpr (B == Basis::bernstein)
			{
				for (std::size_t i = 0; i < n; ++i)
				{
					T ratio = 1;
					for (std::size_t k = 0; k <= i; ++k)
					{
						out[i] += ratio * c[k];
						if (k < i)
							ratio *= T(i - k) / T(n - 1 - k);
					}
				}
			}
			else
			{
				// t T_0=T_1, t T_k=(T_{k-1}+T_{k+1})/2.
				std::vector<T> next(n);
				for (auto i = n; i > 0; --i)
				{
					std::fill(next.begin(), next.end(), T{});
					next[0] = c[i - 1];
					if (i < n)
						next[1] = out[0];
					for (std::size_t j = 1; j < n - i; ++j)
					{
						next[j - 1] += out[j] / 2;
						next[j + 1] += out[j] / 2;
					}
					out.swap(next);
				}
			}
			return out;
		}
	} // namespace conversion

	template <Basis B, RealPolynomial P>
	[[nodiscard]] auto convert(const P& p) -> std::expected<DynamicPolynomial<typename P::value_type, B>, NumericError>
	{
		using T = typename P::value_type;
		using Output = DynamicPolynomial<T, B>;
		auto a = conversion::parameter<P::basis, T>(p.domain);
		auto b = conversion::parameter<B, T>(p.domain);
		if (!a || !b)
			return std::unexpected(!a ? a.error() : b.error());
		for (std::size_t k = 0; k < p.size(); ++k)
			if (!std::isfinite(p[k]))
				return std::unexpected(NumericError::non_finite);
		if (!p.size())
			return Output{{T{}}, p.domain};
		if constexpr (B == P::basis)
		{
			Output copy{std::vector<T>(p.size()), p.domain};
			for (std::size_t k = 0; k < p.size(); ++k)
				copy[k] = p[k];
			return copy;
		}
		auto c = conversion::unpack(p);
		// Substitute t_source = offset + factor * t_destination by affine Horner.
		const T offset = (b->origin - a->origin) / a->scale, factor = b->scale / a->scale;
		std::vector<T> local(c.size());
		for (auto i = c.size(); i > 0; --i)
		{
			for (auto j = c.size() - i; j > 0; --j)
				local[j] = local[j] * offset + local[j - 1] * factor;
			local[0] = local[0] * offset + c[i - 1];
		}
		Output answer{conversion::pack<B>(local), p.domain};
		for (T v : answer.coefficients)
			if (!std::isfinite(v))
				return std::unexpected(NumericError::out_of_range);
		return answer;
	}
} // namespace almond::math::polynomial
