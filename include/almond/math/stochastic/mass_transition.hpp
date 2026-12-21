#pragma once
#include "almond/math/discrete/whitney.hpp"
#include "almond/math/markov/transition.hpp"
namespace almond::math::stochastic
{
	struct SurfaceChain
	{
		markov::Transition transition;
		markov::Law invariant;
	};
	inline auto mass_transition(const discrete::sp::Matrix& m) -> std::expected<SurfaceChain, NumericError>
	{
		auto n = m.rows();
		if (!n || m.cols() != n || n > markov::Law{}.max_size() / n)
			return std::unexpected(NumericError::invalid_argument);
		markov::Law dense(n * n), weights(n);
		bool valid = true;
		m.each(
			[&](auto i, auto j, double v)
			{
				if (!std::isfinite(v) || v < 0 || std::abs(m.at(j, i) - v) > 1e-12 * v)
					valid = false;
				dense[i * n + j] = v;
				weights[i] += v;
			});
		if (!valid)
			return std::unexpected(NumericError::invalid_argument);
		auto p = markov::Transition::from_weights(n, dense);
		if (!p)
			return std::unexpected(p.error().code);
		double sum = std::accumulate(weights.begin(), weights.end(), 0.);
		if (!std::isfinite(sum))
			return std::unexpected(NumericError::out_of_range);
		for (auto& w : weights)
			w /= sum;
		return SurfaceChain{std::move(*p), std::move(weights)};
	}
} // namespace almond::math::stochastic
