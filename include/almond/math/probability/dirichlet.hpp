#pragma once

#include "almond/math/linalg/vector.hpp"
#include "almond/math/probability/gamma.hpp"

namespace almond::math::probability
{
	/// Density with respect to the first N-1 independent coordinates on the simplex.
	template <std::size_t N>
	requires(N >= 2 && N <= (std::uint64_t{1} << 30))
	class Dirichlet
	{
	public:
		using Point = linalg::Vec<double, N>;
		static constexpr auto measure = N == 2 ? Measure::length : N == 3 ? Measure::area : Measure::volume;
		[[nodiscard]] static auto make(Support domain, const Point& shape) noexcept
			-> std::expected<Dirichlet, NumericError>
		{
			double sum = 0, log = 0;
			for (std::size_t i = 0; i < N; ++i)
			{
				if (!std::isfinite(shape[i]))
					return std::unexpected(NumericError::non_finite);
				if (shape[i] <= 0)
					return std::unexpected(NumericError::invalid_argument);
				sum += shape[i];
				log -= std::lgamma(shape[i]);
			}
			log += std::lgamma(sum);
			if (!std::isfinite(log))
				return std::unexpected(NumericError::out_of_range);
			return Dirichlet{domain, shape, log};
		}
		[[nodiscard]] auto support() const noexcept -> Support
		{
			return domain_;
		}
		[[nodiscard]] auto log_pdf(const Point& point) const noexcept -> LogWeight<measure>
		{
			constexpr auto inf = std::numeric_limits<double>::infinity();
			double log = normalization_, sum = 0;
			bool zero = false, singular = false;
			for (std::size_t i = 0; i < N; ++i)
			{
				const auto x = point[i];
				if (!std::isfinite(x))
					return {domain_, 0, WeightStatus::invalid};
				if (x < 0 || x > 1)
					return {domain_, -inf, WeightStatus::outside};
				sum += x;
				if (x > 0)
					log += (shape_[i] - 1) * std::log(x);
				else
				{
					zero |= shape_[i] > 1;
					singular |= shape_[i] < 1;
				}
			}
			if (std::abs(sum - 1) > 8 * N * std::numeric_limits<double>::epsilon())
				return {domain_, -inf, WeightStatus::outside};
			if (singular)
				return {domain_, zero ? std::numeric_limits<double>::quiet_NaN() : inf, WeightStatus::singular};
			return {domain_, zero ? -inf : log, WeightStatus::inside};
		}
		[[nodiscard]] auto pdf(const Point& point) const noexcept -> Density<measure>
		{
			const auto log = log_pdf(point);
			if (log.status == WeightStatus::outside)
				return Density<measure>::outside(domain_);
			if (log.status != WeightStatus::inside)
				return Density<measure>::failure(domain_, log.status);
			const auto p = std::exp(log.value);
			if (!std::isfinite(p))
				return Density<measure>::failure(domain_, WeightStatus::overflow);
			return Density<measure>::make(domain_, p);
		}
		[[nodiscard]] auto sample(sampling::Stream key, sampling::Address at, sampling::Word budget = 64) const noexcept
			-> std::expected<Sample<Point, measure>, NumericError>
		{
			if (!sampling::contains_range(at.dimension, 4ull * N))
				return std::unexpected(NumericError::out_of_range);
			Point x{};
			double max = -std::numeric_limits<double>::infinity();
			for (std::size_t i = 0; i < N; ++i)
			{
				auto coordinate = at;
				coordinate.dimension += static_cast<sampling::Word>(4 * i);
				auto log = univariate::log_gamma_draw(shape_[i], key, coordinate, budget);
				if (!log)
					return std::unexpected(log.error());
				x[i] = *log;
				max = std::max(max, x[i]);
			}
			double sum = 0;
			for (std::size_t i = 0; i < N; ++i)
			{
				x[i] = std::exp(x[i] - max);
				sum += x[i];
			}
			for (std::size_t i = 0; i < N; ++i)
			{
				x[i] /= sum;
				if (!x[i])
					return std::unexpected(NumericError::out_of_range);
			}
			auto density = pdf(x);
			if (!density.valid())
				return std::unexpected(NumericError::out_of_range);
			return Sample<Point, measure>{x, density};
		}

	private:
		Dirichlet(Support domain, const Point& shape, double normalization)
			: domain_(domain), shape_(shape), normalization_(normalization)
		{}
		Support domain_;
		Point shape_;
		double normalization_;
	};
} // namespace almond::math::probability
