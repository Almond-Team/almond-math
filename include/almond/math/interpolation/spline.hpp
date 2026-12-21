#pragma once
#include "almond/math/interpolation/piecewise.hpp"

namespace almond::math::interpolation
{
	enum class Ends
	{
		natural,
		clamped,
		periodic
	};
	namespace cubic
	{
		template <class T>
		struct System
		{
			std::vector<T> lower, main, upper;
			explicit System(std::size_t n) : lower(n), main(n), upper(n) {}
			auto solve(std::vector<T> rhs) const -> Result<std::vector<T>>
			{
				auto diagonal = main;
				for (std::size_t i = 1; i < main.size(); ++i)
				{
					if (!diagonal[i - 1])
						return std::unexpected(NumericError::singular);
					T scale = lower[i] / diagonal[i - 1];
					diagonal[i] -= scale * upper[i - 1];
					rhs[i] -= scale * rhs[i - 1];
				}
				for (auto i = main.size(); i > 0; --i)
				{
					if (!diagonal[i - 1])
						return std::unexpected(NumericError::singular);
					if (i < main.size())
						rhs[i - 1] -= upper[i - 1] * rhs[i];
					rhs[i - 1] /= diagonal[i - 1];
					if (!std::isfinite(rhs[i - 1]))
						return std::unexpected(NumericError::out_of_range);
				}
				return rhs;
			}
			auto periodic(std::vector<T> rhs, T corner) -> Result<std::vector<T>>
			{
				// Remove the symmetric corner pair with one rank-one correction.
				main.front() += corner;
				main.back() += corner;
				std::vector<T> u(main.size());
				u.front() = corner;
				u.back() = -corner;
				auto z = solve(std::move(u)), x = solve(std::move(rhs));
				if (!z || !x)
					return std::unexpected(!z ? z.error() : x.error());
				const T denominator = 1 - z->front() + z->back();
				if (!denominator)
					return std::unexpected(NumericError::singular);
				const T scale = (x->front() - x->back()) / denominator;
				for (std::size_t i = 0; i < main.size(); ++i)
					(*x)[i] += scale * (*z)[i];
				return x;
			}
		};
	} // namespace cubic

	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto spline(Samples<T> data, Ends ends = Ends::natural, std::type_identity_t<T> left = {},
	                          std::type_identity_t<T> right = {}) -> Result<PiecewiseCubic<T>>
	{
		auto x = data.knots(), y = data.values();
		auto n = x.size();
		const bool periodic = ends == Ends::periodic;
		if (periodic && (n < 3 || y.front() != y.back()))
			return std::unexpected(NumericError::invalid_argument);
		if (ends == Ends::clamped && (!std::isfinite(left) || !std::isfinite(right)))
			return std::unexpected(NumericError::non_finite);
		std::vector<T> h(n - 1), delta(n - 1);
		for (std::size_t i = 0; i < n - 1; ++i)
		{
			h[i] = x[i + 1] - x[i];
			delta[i] = (y[i + 1] - y[i]) / h[i];
		}
		const auto size = periodic ? n - 1 : n;
		cubic::System<T> matrix(size);
		std::vector<T> rhs(size);
		for (std::size_t i = periodic ? 0 : 1; i < n - 1; ++i)
		{
			const auto prev = i ? i - 1 : n - 2;
			matrix.lower[i] = h[prev];
			matrix.upper[i] = h[i];
			matrix.main[i] = 2 * (h[prev] + h[i]);
			rhs[i] = 6 * (delta[i] - delta[prev]);
		}
		if (ends == Ends::natural)
			matrix.main.front() = matrix.main.back() = 1;
		if (ends == Ends::clamped)
		{
			matrix.main.front() = 2 * h.front();
			matrix.upper.front() = h.front();
			matrix.main.back() = 2 * h.back();
			matrix.lower.back() = h.back();
			rhs.front() = 6 * (delta.front() - left);
			rhs.back() = 6 * (right - delta.back());
		}
		auto second = periodic ? matrix.periodic(std::move(rhs), h.back()) : matrix.solve(std::move(rhs));
		if (!second)
			return std::unexpected(second.error());
		if (periodic)
			second->push_back(second->front());
		std::vector<T> slopes(n);
		for (std::size_t i = 0; i < n - 1; ++i)
			slopes[i] = delta[i] - h[i] * (2 * (*second)[i] + (*second)[i + 1]) / 6;
		slopes.back() =
			periodic ? slopes.front() : delta.back() + h.back() * ((*second)[n - 2] + 2 * second->back()) / 6;
		return PiecewiseCubic<T>::hermite(std::move(data), slopes);
	}
} // namespace almond::math::interpolation
