#pragma once
#include "almond/math/monte_carlo/variance.hpp"
#include "almond/math/sampling/sobol.hpp"

namespace almond::math::monte_carlo
{
	template <std::size_t N, class Function>
	requires(N > 0 && N <= std::numeric_limits<sampling::Word>::max())
	[[nodiscard]] auto iid(sampling::Stream stream, sampling::Word count, Function&& f) -> Result
	{
		statistics::Moments<> values;
		for (sampling::Word i = 0; i < count; ++i)
		{
			std::array<double, N> x;
			for (sampling::Word d = 0; d < N; ++d)
				x[d] = (double(sampling::philox_word(stream, {i, 0, d})) + .5) * 0x1p-32;
			if (!values.add(f(x)))
				return std::unexpected(Error::non_finite);
		}
		return internal::report(values, ErrorModel::independent, count);
	}
	namespace internal
	{
		template <std::size_t N, class Function>
		auto sobol_mean(sampling::Word count, std::optional<sampling::Stream> key, Function& f)
			-> std::expected<double, Error>
		{
			if (!count)
				return std::unexpected(Error::empty);
			if constexpr (N == 0 || N > sampling::sobol_dimensions_v1)
				return std::unexpected(Error::invalid_design);
			double mean = 0;
			for (sampling::Word i = 0; i < count; ++i)
			{
				std::array<double, N> x;
				for (sampling::Word d = 0; d < N; ++d)
				{
					const auto word = key ? sampling::scrambled_sobol(i, d, *key) : sampling::sobol_word(i, d);
					x[d] = double(*word) * 0x1p-32;
				}
				const double term = f(x);
				if (!std::isfinite(term))
					return std::unexpected(Error::non_finite);
				mean = std::lerp(mean, term, 1. / (i + 1.));
			}
			return mean;
		}
	} // namespace internal
	template <std::size_t N, class Function>
	[[nodiscard]] auto qmc(sampling::Word count, Function&& f) -> Result
	{
		auto mean = internal::sobol_mean<N>(count, {}, f);
		if (!mean)
			return std::unexpected(mean.error());
		return Estimate{*mean, {}, ErrorModel::qmc, 0, count, 0};
	}
	template <std::size_t N, class Function>
	[[nodiscard]] auto rqmc(sampling::Stream first, sampling::Word repeats, sampling::Word count, Function&& f)
		-> Result
	{
		if (!sampling::contains_range(first.replicate, repeats))
			return std::unexpected(Error::invalid_design);
		statistics::Moments<> means;
		for (sampling::Word r = 0; r < repeats; ++r)
		{
			const auto x = internal::sobol_mean<N>(count, sampling::Stream{first.seed, first.replicate + r}, f);
			if (!x)
				return std::unexpected(x.error());
			if (!means.add(*x))
				return std::unexpected(Error::non_finite);
		}
		return internal::report(means, ErrorModel::rqmc, std::uint64_t(repeats) * count);
	}
	[[nodiscard]] inline auto correlated(std::span<const double> trace) -> Result
	{
		statistics::Moments<> values;
		for (auto x : trace)
			if (!values.add(x))
				return std::unexpected(Error::non_finite);
		return internal::report(values, ErrorModel::correlated, trace.size());
	}
} // namespace almond::math::monte_carlo
