#pragma once
#include <numeric>

#include "almond/math/probability/continuous_law.hpp"
#include "almond/math/spectral/fft/product.hpp"
namespace almond::math::markov
{
	enum class Correlation
	{
		direct,
		fft
	};
	enum class Denominator
	{
		fixed,
		overlap
	};
	enum class Window
	{
		positive_monotone,
		fixed
	};
	enum class Scores
	{
		original,
		rank_normal
	};
	using Trace = std::vector<double>;
	inline auto autocovariance(std::span<const double> trace, Correlation method,
	                           Denominator divisor = Denominator::fixed) -> std::expected<Trace, NumericError>
	{
		const auto n = trace.size();
		if (n < 2 || method > Correlation::fft || divisor > Denominator::overlap)
			return std::unexpected(NumericError::invalid_argument);
		auto mean = std::accumulate(trace.begin(), trace.end(), 0.) / double(n);
		if (!std::isfinite(mean))
			return std::unexpected(NumericError::non_finite);
		Trace centered(n), result(n);
		for (std::size_t i = 0; i < n; ++i)
			centered[i] = trace[i] - mean;
		if (method == Correlation::fft)
		{
			auto plan = spectral::ProductPlan<double>::make(n, n, spectral::Product::correlation);
			if (!plan)
				return std::unexpected(plan.error());
			std::vector<numbers::Complex<double>> work(plan->scratch_size());
			Trace full(plan->size());
			auto ok = plan->execute(centered, centered, full, work);
			if (!ok)
				return std::unexpected(ok.error());
			std::copy_n(full.data() + n - 1, n, result.begin());
		}
		else
			for (std::size_t lag = 0; lag < n; lag++)
				for (std::size_t i = lag; i < n; i++)
					result[lag] += centered[i] * centered[i - lag];
		for (std::size_t lag = 0; lag < n; lag++)
		{
			result[lag] /= double(divisor == Denominator::fixed ? n : n - lag);
			if (!std::isfinite(result[lag]))
				return std::unexpected(NumericError::out_of_range);
		}
		return result;
	}
	struct Estimate
	{
		double tau, ess, mcse;
	};
	inline auto estimate(std::span<const double> covariance, std::size_t n, Window window = Window::positive_monotone,
	                     std::size_t max_lag = SIZE_MAX) -> std::expected<Estimate, NumericError>
	{
		if (n < 4 || covariance.size() < 2 || window > Window::fixed)
			return std::unexpected(NumericError::invalid_argument);
		if (!(covariance[0] > 0))
			return std::unexpected(NumericError::degenerate);
		auto end = std::min(max_lag, covariance.size() - 1);
		for (auto c : covariance)
			if (!std::isfinite(c))
				return std::unexpected(NumericError::non_finite);
		double sum = -1, last = INFINITY;
		if (window == Window::fixed)
		{
			for (std::size_t k = 0; k <= end; ++k)
				sum += 2 * covariance[k] / covariance[0];
		}
		else
		{
			if (!end)
				return std::unexpected(NumericError::invalid_argument);
			for (std::size_t k = 0; k < end; k += 2)
			{
				auto pair = (covariance[k] + covariance[k + 1]) / covariance[0];
				if (pair <= 0)
					break;
				last = std::min(last, pair);
				sum += 2 * last;
			}
		}
		if (!(sum > 0 && std::isfinite(sum)))
			return std::unexpected(NumericError::degenerate);
		return Estimate{sum, double(n) / sum, std::sqrt(covariance[0] * sum / double(n))};
	}
	struct Diagnostics
	{
		Estimate mean;
		double split_rhat;
		std::size_t retained;
	};
	/// Chain-major input. Split after removing warm-up, dropping the middle of odd lengths.
	inline auto diagnose(std::span<const double> data, std::size_t chains, std::size_t burn,
	                     Correlation method = Correlation::fft, Scores scores = Scores::original,
	                     Window window = Window::positive_monotone, std::size_t max_lag = SIZE_MAX)
		-> std::expected<Diagnostics, NumericError>
	{
		if (chains < 2 || data.size() % chains || scores > Scores::rank_normal)
			return std::unexpected(NumericError::invalid_argument);
		auto length = data.size() / chains;
		if (burn >= length || length - burn < 8)
			return std::unexpected(NumericError::zero_length);
		auto n = (length - burn) / 2, m = 2 * chains;
		Trace x;
		x.reserve(m * n);
		for (std::size_t j = 0; j < chains; j++)
		{
			auto keep = data.subspan(j * length + burn, length - burn);
			for (auto part : {keep.first(n), keep.last(n)})
				for (auto v : part)
				{
					if (!std::isfinite(v))
						return std::unexpected(NumericError::non_finite);
					x.push_back(v);
				}
		}
		if (scores == Scores::rank_normal)
		{
			auto order = x;
			std::ranges::sort(order);
			auto normal = probability::ContinuousLaw::normal({1, 1}, 0, 1).value();
			for (auto& v : x)
			{
				auto [lo, hi] = std::ranges::equal_range(order, v);
				double rank = double(lo - order.begin()) + .5 * (double(hi - lo) + 1);
				v = normal.quantile((rank - .375) / (double(order.size()) + .25)).value();
			}
		}
		Trace avg(n), means;
		for (std::size_t i = 0; i < m; i++)
		{
			auto part = std::span(x).subspan(i * n, n);
			means.push_back(std::accumulate(part.begin(), part.end(), 0.) / double(n));
			auto c = autocovariance(part, method);
			if (!c)
				return std::unexpected(c.error());
			for (std::size_t k = 0; k < n; ++k)
				avg[k] += (*c)[k] / double(m);
		}
		auto mu = std::accumulate(means.begin(), means.end(), 0.) / double(m);
		double between = 0;
		for (auto v : means)
			between += (v - mu) * (v - mu) / double(m - 1);
		auto within = avg[0] * double(n) / double(n - 1);
		if (!(within > 0))
			return std::unexpected(NumericError::degenerate);
		auto variance = avg[0] + between;
		for (std::size_t k = 1; k < n; k++)
			avg[k] += variance - within;
		avg[0] = variance;
		auto result = estimate(avg, x.size(), window, max_lag);
		if (!result)
			return std::unexpected(result.error());
		return Diagnostics{*result, std::sqrt(variance / within), x.size()};
	}
} // namespace almond::math::markov
