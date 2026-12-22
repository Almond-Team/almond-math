#pragma once

#include <optional>

#include "almond/math/geometry/affine.hpp"
#include "almond/math/markov/transition.hpp"

namespace almond::math::fractals
{
	class MapWeights
	{
		markov::Law initial_;
		std::optional<markov::Transition> matrix_;
		explicit MapWeights(std::span<const double> d) : initial_(d.begin(), d.end()) {}

	public:
		/// The initial distribution has row number n. Conditional rows use zero-based map IDs.
		static auto make(std::span<const double> density, std::span<const double> condition = {})
			-> std::expected<MapWeights, markov::RowError>
		{
			const auto n = density.size();
			if (!n || (!condition.empty() && (condition.size() / n != n || condition.size() % n)))
				return std::unexpected(markov::RowError{NumericError::invalid_argument, n});
			MapWeights result(density);
			double maximum = 0;
			for (double d : density)
			{
				if (!std::isfinite(d) || d < 0)
					return std::unexpected(markov::RowError{NumericError::invalid_argument, n});
				maximum = std::max(maximum, d);
			}
			if (!maximum)
				return std::unexpected(markov::RowError{NumericError::zero_weight, n});
			double sum = 0;
			for (auto& d : result.initial_)
				sum += (d /= maximum);
			for (size_t j = 0; j < n; ++j)
				if ((result.initial_[j] /= sum) == 0 && density[j] != 0)
					return std::unexpected(markov::RowError{NumericError::out_of_range, n});
			if (!condition.empty())
			{
				markov::Law entries(condition.size());
				for (size_t k = 0; k < entries.size(); ++k)
				{
					if (!std::isfinite(condition[k]) || condition[k] < 0)
						return std::unexpected(markov::RowError{NumericError::invalid_argument, k / n});
					entries[k] = result.initial_[k % n] * condition[k];
					if (entries[k] == 0 && condition[k] > 0 && density[k % n] > 0)
						return std::unexpected(markov::RowError{NumericError::out_of_range, k / n});
				}
				auto transition = markov::Transition::from_weights(n, entries);
				if (!transition)
					return std::unexpected(transition.error());
				result.matrix_ = std::move(*transition);
			}
			return result;
		}
		auto size() const
		{
			return initial_.size();
		}
		auto conditional() const
		{
			return matrix_.has_value();
		}
		auto row(std::optional<size_t> previous = {}) const& -> std::span<const double>
		{
			if (previous && *previous >= size())
				return {};
			if (previous && matrix_)
				return matrix_->row(*previous);
			return initial_;
		}
	};
	template <class T, size_t N, class F = void>
	using AffineMap = geometry::Affine<T, F, F, N>;
	template <class T, size_t N, class F = void>
	struct Branch
	{
		geometry::Point<T, F, N> point;
		std::optional<size_t> previous{};
		double mass = 1;
	};
	template <class T, size_t N, class F>
	[[nodiscard]] auto branch(std::span<const AffineMap<T, N, F>> maps, const MapWeights& weights, Branch<T, N, F> root,
	                          unsigned depth, size_t capacity)
		-> std::expected<std::vector<Branch<T, N, F>>, NumericError>
	{
		if (weights.size() != maps.size() || !std::isfinite(root.mass) || root.mass < 0 ||
		    !detail::finite(root.point.coordinates()) || weights.row(root.previous).empty())
			return std::unexpected(NumericError::invalid_argument);
		if (!capacity)
			return std::unexpected(NumericError::out_of_range);
		std::vector<Branch<T, N, F>> layer{root}, next;
		for (unsigned i = 0; i < depth; ++i)
		{
			next.clear();
			for (auto& item : layer)
			{
				auto row = weights.row(item.previous);
				for (size_t j = 0; j < row.size(); ++j)
				{
					if (!row[j])
						continue;
					if (next.size() >= capacity)
						return std::unexpected(NumericError::out_of_range);
					auto point = geometry::transform_point(maps[j], item.point);
					const double mass = item.mass * row[j];
					if (!detail::finite(point.coordinates()) || (!mass && item.mass))
						return std::unexpected(NumericError::out_of_range);
					next.push_back({point, j, mass});
				}
			}
			layer.swap(next);
		}
		return layer;
	}
} // namespace almond::math::fractals
