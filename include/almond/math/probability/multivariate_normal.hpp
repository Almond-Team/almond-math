#pragma once

#include <numbers>
#include <optional>

#include "almond/math/linalg/cholesky.hpp"
#include "almond/math/linalg/psd.hpp"
#include "almond/math/linalg/vector_ops.hpp"
#include "almond/math/probability/continuous_law.hpp"

namespace almond::math::probability
{
	template <CoordinateSpace V, CoordinateSpace Latent = typename linalg::PsdFactor<V, double>::Latent>
	class MultivariateNormal
	{
	public:
		using Point = Element<V, double>;
		using Input = Element<Latent, double>;
		using Columns = linalg::LinearMap<Latent, V, double>;
		using Matrix = linalg::LinearMap<V, V, double>;
		static constexpr auto n = space_traits<V>::dimension;
		static constexpr auto m = space_traits<Latent>::dimension;
		static constexpr auto measure = n == 1 ? Measure::length : n == 2 ? Measure::area : Measure::volume;

		[[nodiscard]] static auto from_covariance(Support domain, Point mean, const Matrix& covariance,
		                                          linalg::RankTolerance<double> tolerance = {}) noexcept
			-> std::expected<MultivariateNormal, NumericError>
		requires std::same_as<Latent, typename linalg::PsdFactor<V, double>::Latent>
		{
			const auto factor = linalg::psd_factor(covariance, tolerance);
			if (!factor)
				return std::unexpected(factor.error());
			return prepare(domain, mean, factor->columns, covariance, factor->rank, factor->rank.count);
		}

		[[nodiscard]] static auto from_factor(Support domain, Point mean, const Columns& factor,
		                                      linalg::RankTolerance<double> tolerance = {}) noexcept
			-> std::expected<MultivariateNormal, NumericError>
		{
			if (!linalg::factorization::finite(factor))
				return std::unexpected(NumericError::non_finite);
			const auto cov = linalg::compose(factor, linalg::transpose(factor));
			const auto rank = linalg::psd_factor(cov, tolerance);
			if (!rank)
				return std::unexpected(rank.error());
			return prepare(domain, mean, factor, cov, rank->rank, m);
		}
		[[nodiscard]] auto factor() const noexcept -> const Columns&
		{
			return factor_;
		}
		[[nodiscard]] auto rank() const noexcept -> linalg::RankEstimate<double>
		{
			return rank_;
		}
		[[nodiscard]] auto support() const noexcept -> Support
		{
			return domain_;
		}
		[[nodiscard]] auto transform(const Input& z) const noexcept -> std::expected<Point, NumericError>
		{
			if (!detail::finite(z))
				return std::unexpected(NumericError::non_finite);
			auto result = mean_ + linalg::apply(factor_, z);
			if (!detail::finite(result))
				return std::unexpected(NumericError::out_of_range);
			return result;
		}
		[[nodiscard]] auto sample(sampling::Stream key, sampling::Address at) const noexcept
			-> std::expected<Point, NumericError>
		{
			if (!sampling::contains_range(at.dimension, 2ull * active_))
				return std::unexpected(NumericError::out_of_range);
			Input z{};
			const auto normal = *ContinuousLaw::normal(domain_, 0, 1);
			for (std::size_t i = 0; i < active_; ++i)
			{
				auto lane = at;
				lane.dimension += static_cast<sampling::Word>(2 * i);
				const auto draw = normal.sample(key, lane);
				if (!draw)
					return std::unexpected(draw.error());
				detail::coordinate(z, i) = draw->value;
			}
			return transform(z);
		}
		[[nodiscard]] auto log_pdf(const Point& x) const noexcept -> std::expected<LogWeight<measure>, NumericError>
		{
			if (!detail::finite(x))
				return std::unexpected(NumericError::non_finite);
			if (!spd_)
				return std::unexpected(NumericError::singular);
			const auto z = spd_->solve_lower(x - mean_);
			if (!z)
				return std::unexpected(z.error());
			double sum = 0;
			for (std::size_t i = 0; i < n; ++i)
			{
				const auto v = detail::coordinate(*z, i);
				sum += v * v;
			}
			return LogWeight<measure>{
				domain_, -.5 * (sum + spd_->log_determinant() + double(n) * std::log(2 * std::numbers::pi)),
				WeightStatus::inside};
		}
		[[nodiscard]] auto pdf(const Point& x) const noexcept -> std::expected<Density<measure>, NumericError>
		{
			const auto log = log_pdf(x);
			if (!log)
				return std::unexpected(log.error());
			const auto p = std::exp(log->value);
			if (!std::isfinite(p))
				return std::unexpected(NumericError::out_of_range);
			return Density<measure>::make(domain_, p);
		}

	private:
		MultivariateNormal(Support domain, Point mean, Columns factor, linalg::RankEstimate<double> rank,
		                   std::size_t active)
			: domain_(domain), mean_(mean), factor_(factor), rank_(rank), active_(active)
		{}
		static auto prepare(Support domain, Point mean, Columns factor, const Matrix& covariance,
		                    linalg::RankEstimate<double> rank, std::size_t active) noexcept
			-> std::expected<MultivariateNormal, NumericError>
		{
			if (!detail::finite(mean))
				return std::unexpected(NumericError::non_finite);
			MultivariateNormal result{domain, mean, factor, rank, active};
			if (rank.count == n)
			{
				const auto spd = linalg::cholesky(covariance);
				if (!spd)
					return std::unexpected(spd.error());
				result.spd_ = *spd;
			}
			return result;
		}
		Support domain_;
		Point mean_;
		Columns factor_;
		linalg::RankEstimate<double> rank_;
		std::size_t active_;
		std::optional<linalg::Cholesky<V, double>> spd_;
	};
} // namespace almond::math::probability
