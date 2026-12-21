#pragma once

#include <utility>

#include "almond/math/probability/pushforward.hpp"
#include "almond/math/probability/univariate.hpp"

namespace almond::math::probability
{
	namespace univariate
	{
		template <class Law>
		concept Continuous = requires(const Law& model, double x) {
			{
				model.pdf(x)
			} -> std::same_as<ScalarDensity>;
			{
				model.cdf(x)
			} -> std::same_as<ScalarResult>;
			{
				model.quantile(x)
			} -> std::same_as<ScalarResult>;
			{
				model.support()
			} -> std::same_as<Support>;
		};

		template <Continuous Law>
		auto inverse_draw(const Law& model, double u) -> std::expected<ScalarSample, NumericError>
		{
			const auto x = model.quantile(u);
			if (!x)
				return std::unexpected(x.error());
			auto w = model.pdf(*x);
			if (w.status() != WeightStatus::inside)
				return std::unexpected(NumericError::ill_conditioned);
			return ScalarSample{*x, w};
		}
	} // namespace univariate

	template <univariate::Continuous Law>
	class Truncated
	{
	public:
		[[nodiscard]] static auto make(Support domain, Law law, double low, double high)
			-> std::expected<Truncated, NumericError>
		{
			if (!std::isfinite(low) || !std::isfinite(high))
				return std::unexpected(NumericError::non_finite);
			if (low > high)
				return std::unexpected(NumericError::invalid_argument);
			const auto a = law.cdf(low), b = law.cdf(high);
			if (!a || !b)
				return std::unexpected(a ? b.error() : a.error());
			if (!(*b > *a))
				return std::unexpected(NumericError::zero_weight);
			return Truncated{domain, std::move(law), low, high, *a, *b};
		}
		[[nodiscard]] auto support() const noexcept -> Support
		{
			return domain_;
		}
		[[nodiscard]] auto retained_mass() const noexcept -> double
		{
			return end_ - begin_;
		}
		[[nodiscard]] auto pdf(double x) const -> ScalarDensity
		{
			if (x < low_ || x > high_)
				return ScalarDensity::outside(domain_);
			return change_measure<Measure::length>(law_.pdf(x), domain_, retained_mass());
		}
		[[nodiscard]] auto cdf(double x) const -> ScalarResult
		{
			if (x <= low_)
				return 0.;
			if (x >= high_)
				return 1.;
			const auto f = law_.cdf(x);
			if (!f)
				return std::unexpected(f.error());
			return std::clamp((*f - begin_) / retained_mass(), 0., 1.);
		}
		[[nodiscard]] auto quantile(double p) const -> ScalarResult
		{
			if (!univariate::valid_probability(p))
				return std::unexpected(univariate::invalid(p));
			const auto x = law_.quantile(std::lerp(begin_, end_, p));
			if (!x)
				return std::unexpected(x.error());
			return std::clamp(*x, low_, high_);
		}
		[[nodiscard]] auto sample(sampling::Stream key, sampling::Address at) const
			-> std::expected<ScalarSample, NumericError>
		{
			return univariate::inverse_draw(*this, univariate::open_parameter(key, at));
		}

	private:
		Truncated(Support domain, Law law, double low, double high, double a, double b)
			: domain_(domain), law_(std::move(law)), low_(low), high_(high), begin_(a), end_(b)
		{}
		Support domain_;
		Law law_;
		double low_, high_, begin_, end_;
	};

	template <univariate::Continuous Law>
	class AffineLaw
	{
	public:
		[[nodiscard]] static auto make(Support domain, Law law, double scale, double shift = 0)
			-> std::expected<AffineLaw, NumericError>
		{
			if (!std::isfinite(scale) || !std::isfinite(shift))
				return std::unexpected(NumericError::non_finite);
			if (scale == 0)
				return std::unexpected(NumericError::singular);
			return AffineLaw{domain, std::move(law), scale, shift};
		}
		[[nodiscard]] auto support() const noexcept -> Support
		{
			return domain_;
		}
		[[nodiscard]] auto pdf(double y) const -> ScalarDensity
		{
			return change_measure<Measure::length>(law_.pdf((y - shift_) / scale_), domain_, scale_);
		}
		[[nodiscard]] auto cdf(double y) const -> ScalarResult
		{
			const auto result = law_.cdf((y - shift_) / scale_);
			if (!result || scale_ > 0)
				return result;
			return 1 - *result;
		}
		[[nodiscard]] auto quantile(double p) const -> ScalarResult
		{
			if (!univariate::valid_probability(p))
				return std::unexpected(univariate::invalid(p));
			const auto x = law_.quantile(scale_ > 0 ? p : 1 - p);
			if (!x)
				return std::unexpected(x.error());
			return std::fma(scale_, *x, shift_);
		}
		[[nodiscard]] auto sample(sampling::Stream key, sampling::Address at) const
			-> std::expected<ScalarSample, NumericError>
		{
			return univariate::inverse_draw(*this, univariate::open_parameter(key, at));
		}

	private:
		AffineLaw(Support domain, Law law, double scale, double shift)
			: domain_(domain), law_(std::move(law)), scale_(scale), shift_(shift)
		{}
		Support domain_;
		Law law_;
		double scale_, shift_;
	};

	template <univariate::Continuous A, univariate::Continuous B = A>
	class Mixture
	{
	public:
		[[nodiscard]] static auto make(A a, B b, double p) -> std::expected<Mixture, NumericError>
		{
			if (a.support() != b.support())
				return std::unexpected(NumericError::invalid_argument);
			if (!univariate::valid_probability(p))
				return std::unexpected(univariate::invalid(p));
			return Mixture{std::move(a), std::move(b), p};
		}
		[[nodiscard]] auto support() const noexcept -> Support
		{
			return a_.support();
		}
		[[nodiscard]] auto pdf(double x) const -> ScalarDensity
		{
			const auto weighted = [&](auto& law, double p)
			{
				if (p == 0)
					return ScalarDensity::outside(support());
				const auto f = law.pdf(x);
				if (f.status() != WeightStatus::inside)
					return f;
				return ScalarDensity::make(support(), p * f.value());
			};
			return combine(weighted(a_, p_), weighted(b_, 1 - p_));
		}
		[[nodiscard]] auto cdf(double x) const -> ScalarResult
		{
			if (p_ == 0)
				return b_.cdf(x);
			if (p_ == 1)
				return a_.cdf(x);
			const auto a = a_.cdf(x), b = b_.cdf(x);
			if (!a || !b)
				return std::unexpected(a ? b.error() : a.error());
			return std::lerp(*b, *a, p_);
		}
		[[nodiscard]] auto quantile(double p) const -> ScalarResult
		{
			if (!univariate::valid_probability(p))
				return std::unexpected(univariate::invalid(p));
			if (p_ == 0)
				return b_.quantile(p);
			if (p_ == 1)
				return a_.quantile(p);
			const auto a = a_.quantile(p), b = b_.quantile(p);
			if (!a || !b)
				return std::unexpected(a ? b.error() : a.error());
			auto lo = std::min(*a, *b), hi = std::max(*a, *b);
			if (p == 0)
				return lo;
			if (p == 1)
				return hi;
			if (!std::isfinite(lo) || !std::isfinite(hi))
				return std::unexpected(NumericError::out_of_range);
			for (unsigned k = 0; k < 2200; ++k)
			{
				const auto mid = std::midpoint(lo, hi);
				if (mid == lo || mid == hi)
					return hi;
				const auto f = cdf(mid);
				if (!f)
					return std::unexpected(f.error());
				if (*f < p)
					lo = mid;
				else
					hi = mid;
			}
			return std::unexpected(NumericError::no_convergence);
		}
		[[nodiscard]] auto sample(sampling::Stream key, sampling::Address at) const
			-> std::expected<ScalarSample, NumericError>
		{
			if (!sampling::contains_range(at.dimension, 2))
				return std::unexpected(NumericError::out_of_range);
			const bool first = univariate::open_parameter(key, at) < p_;
			++at.dimension;
			const auto u = univariate::open_parameter(key, at);
			const auto x = first ? a_.quantile(u) : b_.quantile(u);
			if (!x)
				return std::unexpected(x.error());
			const auto w = pdf(*x);
			if (w.status() != WeightStatus::inside)
				return std::unexpected(NumericError::ill_conditioned);
			return ScalarSample{*x, w};
		}

	private:
		Mixture(A a, B b, double p) : a_(std::move(a)), b_(std::move(b)), p_(p) {}
		A a_;
		B b_;
		double p_;
	};
} // namespace almond::math::probability
