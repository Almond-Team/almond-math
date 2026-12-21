#pragma once

#include <numbers>

#include "almond/math/geometry/roles.hpp"
#include "almond/math/probability/univariate.hpp"

namespace almond::math::probability
{
	template <class Frame = void>
	class VonMisesFisher
	{
		using Vec = linalg::Vec3<double, Frame>;
		static constexpr auto tau = 2 * std::numbers::pi;

	public:
		using Direction = geometry::Direction<double, Frame>;
		using Result = Sample<Direction, Measure::solid_angle>;
		using Pdf = Density<Measure::solid_angle>;

		[[nodiscard]] static auto make(Support domain, Direction mean, double concentration) noexcept
			-> std::expected<VonMisesFisher, NumericError>
		{
			if (!std::isfinite(concentration))
				return std::unexpected(NumericError::non_finite);
			if (concentration < 0)
				return std::unexpected(NumericError::invalid_argument);
			auto axis = linalg::try_normalize(mean.coordinates());
			if (!axis)
				return std::unexpected(axis.error());
			const Vec helper = std::abs((*axis)[0]) < .75 ? linalg::make_vec<double, Frame>(1., 0., 0.) :
			                                                linalg::make_vec<double, Frame>(0., 1., 0.);
			const auto u = *linalg::try_normalize(linalg::cross(helper, *axis));
			return VonMisesFisher{domain, *axis, u, linalg::cross(*axis, u), concentration};
		}
		[[nodiscard]] auto support() const noexcept -> Support
		{
			return domain_;
		}
		[[nodiscard]] auto log_pdf(Direction point) const noexcept -> LogWeight<Measure::solid_angle>
		{
			const auto& x = point.coordinates();
			if (!detail::finite(x))
				return {domain_, 0, WeightStatus::invalid};
			if (std::abs(linalg::dot(x, x) - 1) > 64 * std::numeric_limits<double>::epsilon())
				return {domain_, -std::numeric_limits<double>::infinity(), WeightStatus::outside};
			// Squared separation preserves small angles where dot(axis,x) rounds to one.
			const auto delta = x - axis_;
			return {domain_, log_peak_ - .5 * k_ * linalg::dot(delta, delta), WeightStatus::inside};
		}
		[[nodiscard]] auto pdf(Direction point) const noexcept -> Pdf
		{
			const auto log = log_pdf(point);
			if (log.status == WeightStatus::outside)
				return Pdf::outside(domain_);
			if (log.status != WeightStatus::inside)
				return Pdf::failure(domain_, log.status);
			return Pdf::make(domain_, std::exp(log.value));
		}
		[[nodiscard]] auto transform(double u, double v) const noexcept -> std::expected<Result, NumericError>
		{
			if (!std::isfinite(u) || !std::isfinite(v))
				return std::unexpected(NumericError::non_finite);
			if (u < 0 || u >= 1 || v < 0 || v >= 1)
				return std::unexpected(NumericError::invalid_argument);
			const auto height = k_ <= std::numeric_limits<double>::epsilon() ? 2 * u : -std::log1p(-u * range_) / k_;
			const auto radius = std::sqrt(std::max(0., height * (2 - height)));
			const auto xyz = scale(axis_, 1 - height) + scale(u_, radius * std::cos(tau * v)) +
			                 scale(v_, radius * std::sin(tau * v));
			const Direction point{xyz};
			const auto weight = pdf(point);
			if (weight.status() != WeightStatus::inside)
				return std::unexpected(NumericError::ill_conditioned);
			return Result{point, weight};
		}
		[[nodiscard]] auto sample(sampling::Stream key, sampling::Address at) const noexcept
			-> std::expected<Result, NumericError>
		{
			if (!sampling::contains_range(at.dimension, 2))
				return std::unexpected(NumericError::out_of_range);
			const auto u = univariate::open_parameter(key, at);
			++at.dimension;
			return transform(u, univariate::open_parameter(key, at));
		}

	private:
		VonMisesFisher(Support domain, Vec axis, Vec u, Vec v, double k)
			: domain_(domain), axis_(axis), u_(u), v_(v), k_(k), range_(k > 400 ? 1. : -std::expm1(-2 * k)),
			  log_peak_(k == 0 ? -std::log(2 * tau) : std::log(k / range_) - std::log(tau))
		{}
		Support domain_;
		Vec axis_, u_, v_;
		double k_, range_, log_peak_;
	};
} // namespace almond::math::probability
