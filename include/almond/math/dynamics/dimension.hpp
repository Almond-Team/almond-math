#pragma once

#include <optional>
#include <set>
#include <vector>

#include "almond/math/linalg/vector_ops.hpp"

namespace almond::math::dynamics
{
	enum class Scaling
	{
		boxes,
		unordered_pairs
	};
	enum class FitStatus
	{
		insufficient,
		saturated,
		unstable,
		estimated
	};
	struct ScaleFit
	{
		std::vector<std::uint64_t> counts;
		std::vector<double> scales;
		std::uint64_t population{};
		Scaling kind{};
		size_t first{}, end{};
		std::optional<double> slope;
		double residual{};
		FitStatus status = FitStatus::insufficient;
	};
	template <size_t N>
	[[nodiscard]] auto dimension(std::span<const linalg::Vec<double, N>> points, std::span<const double> scales,
	                             Scaling kind, size_t first, size_t end, linalg::Vec<double, N> offset = {},
	                             double max_log_error = .2) -> std::expected<ScaleFit, NumericError>
	{
		ScaleFit f;
		if (first > end || end > scales.size() || !almond::math::detail::finite(offset) || !(max_log_error >= 0))
			return std::unexpected(NumericError::invalid_argument);
		f.first = first;
		f.end = end;
		f.kind = kind;
		for (auto& x : points)
			if (!almond::math::detail::finite(x))
				return std::unexpected(NumericError::non_finite);
		auto n = points.size();
		bool pairs = kind == Scaling::unordered_pairs;
		if (pairs && n > 1 && n > UINT64_MAX / (n - 1))
			return std::unexpected(NumericError::out_of_range);
		f.population = pairs ? n * (n - 1) / 2 : n;
		for (double h : scales)
		{
			if (!std::isfinite(h) || h <= 0 || (!f.scales.empty() && h <= f.scales.back()))
				return std::unexpected(NumericError::invalid_argument);
			f.scales.push_back(h);
			std::uint64_t count = 0;
			if (pairs)
			{
				for (size_t i = 0; i < n; ++i)
					for (size_t j = 0; j < i; ++j)
					{
						double d = 0;
						for (size_t k = 0; k < N; ++k)
							d = std::hypot(d, points[i][k] - points[j][k]);
						count += d <= h;
					}
			}
			else
			{
				std::set<std::array<std::int64_t, N>> boxes;
				for (auto& p : points)
				{
					std::array<std::int64_t, N> key{};
					for (size_t k = 0; k < N; ++k)
					{
						auto u = std::floor(p[k] / h - offset[k]);
						if (!(u >= -0x1p63 && u < 0x1p63))
							return std::unexpected(NumericError::out_of_range);
						key[k] = std::int64_t(u);
					}
					boxes.insert(key);
				}
				count = boxes.size();
			}
			f.counts.push_back(count);
		}
		if (end - first < 3 || n < 2)
			return f;
		double xbar = 0, ybar = 0;
		auto x = [&](size_t i)
		{
			return (pairs ? 1. : -1.) * std::log(scales[i]);
		};
		auto y = [&](size_t i)
		{
			return std::log(double(f.counts[i]) / (pairs ? double(f.population) : 1.));
		};
		for (size_t i = first; i < end; ++i)
		{
			if (!f.counts[i] || f.counts[i] == f.population)
			{
				f.status = FitStatus::saturated;
				return f;
			}
			xbar += x(i);
			ybar += y(i);
		}
		xbar /= double(end - first);
		ybar /= double(end - first);
		double xx = 0, xy = 0;
		for (size_t i = first; i < end; ++i)
		{
			xx += (x(i) - xbar) * (x(i) - xbar);
			xy += (x(i) - xbar) * (y(i) - ybar);
		}
		if (!xx)
			return f;
		f.slope = xy / xx;
		for (size_t i = first; i < end; ++i)
			f.residual = std::max(f.residual, std::abs(y(i) - ybar - *f.slope * (x(i) - xbar)));
		f.status = f.residual > max_log_error || !(*f.slope > 0) ? FitStatus::unstable : FitStatus::estimated;
		return f;
	}
} // namespace almond::math::dynamics
