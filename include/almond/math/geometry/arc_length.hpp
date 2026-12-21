#pragma once
#include <expected>

#include "almond/math/calculus/quadrature.hpp"
#include "almond/math/roots/bracket.hpp"
namespace almond::math::geometry
{
	enum class Plateau
	{
		reject,
		first,
		last
	};
	enum class ArcError
	{
		invalid,
		ambiguous,
		quadrature,
		inversion
	};
	template <std::floating_point T, class Velocity>
	class ArcLength
	{
		using Options = calculus::quadrature::Options<T>;
		std::vector<T> knots_, prefix_;
		Velocity velocity_;
		Options options_;
		T error_{};
		std::size_t count_{};
		ArcLength(std::span<const T> knots, Velocity velocity, Options options)
			: knots_(knots.begin(), knots.end()), prefix_(1), velocity_(std::move(velocity)), options_(options)
		{}
		auto measure(T a, T b, Options o) const
		{
			return calculus::quadrature::integrate(
				a, b,
				[&](T t)
				{
					auto v = velocity_(t);
					if constexpr (std::floating_point<decltype(v)>)
						return std::abs(v);
					else
						return linalg::length(v);
				},
				o);
		}

	public:
		static auto prepare(std::span<const T> knots, Velocity velocity, Options o = {})
			-> std::expected<ArcLength, ArcError>
		{
			if (knots.size() < 2 || !o.breaks.empty() || o.rule <= calculus::quadrature::Rule::gauss5)
				return std::unexpected(ArcError::invalid);
			ArcLength path(knots, std::move(velocity), o);
			o.atol /= T(knots.size() - 1);
			for (std::size_t i = 1; i < knots.size(); ++i)
			{
				if (!(knots[i] > knots[i - 1]))
					return std::unexpected(ArcError::invalid);
				auto r = path.measure(knots[i - 1], knots[i], o);
				T sum = path.length() + r.value;
				if (!r || !std::isfinite(sum) || (r.value > 0 && sum == path.length()))
					return std::unexpected(ArcError::quadrature);
				path.prefix_.push_back(sum);
				path.error_ += *r.error;
				path.count_ += r.evaluations;
				o.budget -= r.evaluations;
				o.splits -= r.splits;
			}
			return path;
		}
		auto length() const -> T
		{
			return prefix_.back();
		}
		auto error() const -> T
		{
			return error_;
		}
		auto evaluations() const -> std::size_t
		{
			return count_;
		}
		auto parameter(T distance, T tolerance, Plateau policy = Plateau::reject) const -> std::expected<T, ArcError>
		{
			if (!(distance >= 0 && distance <= length() && tolerance > 0 && std::isfinite(tolerance)))
				return std::unexpected(ArcError::invalid);
			if (error_ >= tolerance)
				return std::unexpected(ArcError::quadrature);
			auto [lo, hi] = std::equal_range(prefix_.begin(), prefix_.end(), distance);
			auto i = std::size_t(lo - prefix_.begin());
			if (lo != hi)
			{
				if (hi - lo > 1 && policy == Plateau::reject)
					return std::unexpected(ArcError::ambiguous);
				return policy == Plateau::last ? knots_[std::size_t(hi - prefix_.begin() - 1)] : knots_[i];
			}
			T a = knots_[i - 1], b = knots_[i], bound = (tolerance - error_) / 2;
			Options o = options_;
			o.atol = bound;
			o.rtol = 0;
			bool failed = false;
			auto residual = [&](T t)
			{
				if (t == a)
					return prefix_[i - 1] - distance;
				if (t == b)
					return prefix_[i] - distance;
				auto r = measure(a, t, o);
				o.budget -= r.evaluations;
				if (!r)
				{
					failed = true;
					return std::numeric_limits<T>::quiet_NaN();
				}
				return prefix_[i - 1] + r.value - distance;
			};
			roots::Options<T> solve;
			solve.criterion = roots::Criterion::residual;
			solve.residual = bound;
			auto root = roots::brent(residual, a, b, solve);
			if (failed)
				return std::unexpected(ArcError::quadrature);
			if (!root.converged())
				return std::unexpected(ArcError::inversion);
			return *root.estimate;
		}
	};
} // namespace almond::math::geometry
