#pragma once
#include <algorithm>
#include <cmath>
#include <expected>
#include <numeric>
#include <span>
#include <vector>

#include "almond/math/core/numeric_error.hpp"
namespace almond::math::markov
{
	struct RowError
	{
		NumericError code;
		std::size_t row;
	};
	using Law = std::vector<double>;
	struct Class
	{
		std::vector<std::size_t> states;
		bool closed{};
		std::size_t period{};
		Law stationary;
		bool absorbing() const noexcept
		{
			return closed && states.size() == 1;
		}
	};
	class Transition
	{
		using Id = std::size_t;
		Id n_;
		Law p_;
		Transition(Id n, std::span<const double> p) : n_(n), p_(p.begin(), p.end()) {}
		static auto build(Id n, std::span<const double> p, double tol, bool normalize)
			-> std::expected<Transition, RowError>
		{
			if (!n || p.size() / n != n || p.size() % n || !(tol >= 0 && tol < 1))
				return std::unexpected(RowError{NumericError::invalid_argument, 0});
			Transition t(n, p);
			for (Id i = 0; i < n; ++i)
			{
				auto row = std::span(t.p_).subspan(i * n, n);
				double largest = 0;
				for (double x : row)
				{
					if (!std::isfinite(x) || x < 0 || (!normalize && x > 1))
						return std::unexpected(RowError{NumericError::invalid_argument, i});
					largest = std::max(largest, x);
				}
				if (largest == 0)
					return std::unexpected(RowError{NumericError::zero_weight, i});
				if (normalize)
					for (auto& x : row)
						x /= largest;
				auto sum = std::accumulate(row.begin(), row.end(), 0.);
				if (!normalize && std::abs(sum - 1) > tol)
					return std::unexpected(RowError{NumericError::invalid_argument, i});
				for (auto& x : row)
					x /= sum;
			}
			return t;
		}
		bool law(std::span<const double> weights, double tol) const
		{
			if (weights.size() != n_ || !(tol >= 0 && tol < 1))
				return false;
			for (auto x : weights)
				if (!(x >= 0 && x <= 1))
					return false;
			return std::abs(std::accumulate(weights.begin(), weights.end(), 0.) - 1) <= tol;
		}
		// Eliminate states using sums of outgoing off-diagonal weights.
		auto stationary(Class& block) const -> bool
		{
			const auto& ids = block.states;
			const Id m = ids.size();
			Law q(m * m), v(m);
			for (Id i = 0; i < m; i++)
				for (Id j = 0; j < m; j++)
					q[i * m + j] = p_[ids[i] * n_ + ids[j]];
			for (Id r = m - 1; r > 0; r--)
			{
				double sum = 0;
				for (Id j = 0; j < r; j++)
					sum += q[r * m + j];
				if (!(sum > 0))
					return false;
				for (Id i = 0; i < r; i++)
				{
					q[i * m + r] /= sum;
					for (Id j = 0; j < r; j++)
						q[i * m + j] += q[i * m + r] * q[r * m + j];
				}
			}
			v[0] = 1;
			for (Id j = 1; j < m; j++)
				for (Id i = 0; i < j; i++)
					v[j] += v[i] * q[i * m + j];
			double sum = std::accumulate(v.begin(), v.end(), 0.);
			if (!std::isfinite(sum))
				return false;
			block.stationary.resize(n_);
			for (Id i = 0; i < m; i++)
				block.stationary[ids[i]] = v[i] / sum;
			auto next = propagate(block.stationary);
			if (!next)
				return false;
			for (Id i = 0; i < n_; i++)
				if (std::abs((*next)[i] - block.stationary[i]) > 1.e-10)
					return false;
			return true;
		}

	public:
		static auto make(Id n, std::span<const double> matrix, double tolerance = 1.e-12)
		{
			return build(n, matrix, tolerance, false);
		}
		static auto from_weights(Id n, std::span<const double> weights)
		{
			return build(n, weights, 0, true);
		}
		auto size() const noexcept
		{
			return n_;
		}
		auto row(Id i) const& -> std::span<const double>
		{
			return i < n_ ? std::span<const double>(p_).subspan(i * n_, n_) : std::span<const double>{};
		}
		auto row(Id) const&& = delete;
		auto step(Id current, double u) const -> std::expected<Id, NumericError>
		{
			if (current >= n_ || !(u >= 0 && u < 1))
				return std::unexpected(NumericError::out_of_range);
			double sum = 0;
			Id last = 0;
			for (Id j = 0; j < n_; j++)
			{
				auto w = p_[current * n_ + j];
				if (w > 0)
					last = j;
				sum += w;
				if (u < sum)
					return j;
			}
			return last;
		}
		auto propagate(std::span<const double> weights) const -> std::expected<Law, NumericError>
		{
			if (!law(weights, 1.e-12))
				return std::unexpected(NumericError::invalid_argument);
			Law next(n_);
			for (Id i = 0; i < n_; i++)
				for (Id j = 0; j < n_; j++)
					next[j] += weights[i] * p_[i * n_ + j];
			return next;
		}
		auto detailed_balance(std::span<const double> weights, double tol = 1.e-12) const
			-> std::expected<bool, NumericError>
		{
			if (!law(weights, tol))
				return std::unexpected(NumericError::invalid_argument);
			for (Id i = 0; i < n_; i++)
				for (Id j = 0; j < i; j++)
					if (std::abs(weights[i] * p_[i * n_ + j] - weights[j] * p_[j * n_ + i]) > tol)
						return false;
			return true;
		}
		auto classes() const -> std::expected<std::vector<Class>, NumericError>
		{
			std::vector<Class> blocks;
			std::vector<bool> used(n_);
			for (Id seed = 0; seed < n_; seed++)
			{
				if (used[seed])
					continue;
				auto distances = [&](bool reverse)
				{
					std::vector<Id> queue{seed}, distance(n_, n_);
					distance[seed] = 0;
					for (Id k = 0; k < queue.size(); k++)
					{
						auto i = queue[k];
						for (Id j = 0; j < n_; j++)
							if (distance[j] == n_ && p_[reverse ? j * n_ + i : i * n_ + j] > 0)
							{
								distance[j] = distance[i] + 1;
								queue.push_back(j);
							}
					}
					return distance;
				};
				auto forward = distances(false), backward = distances(true);
				auto& block = blocks.emplace_back();
				block.closed = true;
				for (Id i = 0; i < n_; i++)
					if (forward[i] != n_ && backward[i] != n_)
					{
						block.states.push_back(i);
						used[i] = true;
						for (Id j = 0; j < n_; j++)
							if (p_[i * n_ + j] > 0)
							{
								if (backward[j] == n_)
									block.closed = false;
								else
									block.period = std::gcd(block.period, forward[i] + 1 - forward[j]);
							}
					}
				if (block.closed && !stationary(block))
					return std::unexpected(NumericError::ill_conditioned);
			}
			return blocks;
		}
	};
} // namespace almond::math::markov
