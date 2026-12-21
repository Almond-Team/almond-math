#pragma once

#include <optional>

#include "almond/math/probability/measure.hpp"
#include "almond/math/statistics/moments.hpp"

namespace almond::math::monte_carlo
{
	enum class Error
	{
		missing_support,
		incompatible,
		invalid_probability,
		non_finite,
		empty,
		invalid_budget,
		invalid_design
	};
	enum class Coverage
	{
		assumed_complete,
		known_gap
	};
	template <std::size_t N>
	using Channels = std::conditional_t<N == 1, double, linalg::Vec<double, N>>;

	namespace internal
	{
		template <std::size_t N>
		constexpr auto vector(Channels<N> x) noexcept -> linalg::Vec<double, N>
		{
			if constexpr (N == 1)
				return linalg::make_vec(x);
			else
				return x;
		}
		template <std::size_t N>
		constexpr auto channels(const linalg::Vec<double, N>& x) noexcept -> Channels<N>
		{
			if constexpr (N == 1)
				return x[0];
			else
				return x;
		}
	} // namespace internal

	/// A failed observation invalidates the integral. The caller must certify coverage beyond the tested probes.
	template <probability::Measure M, std::size_t N = 1>
	requires(N > 0)
	class Importance
	{
	public:
		using Value = Channels<N>;
		using Weight = probability::Weight<M>;
		explicit Importance(probability::Support support, Coverage coverage) noexcept : support_(support)
		{
			if (coverage != Coverage::assumed_complete)
				error_ = Error::missing_support;
		}
		/// Check a known event without counting it as a random draw.
		[[nodiscard]] auto probe(Value value, Weight p) noexcept -> std::expected<void, Error>
		{
			if (error_)
				return std::unexpected(*error_);
			if (p.support() != support_)
				return fail(Error::incompatible);
			if (!p.valid())
				return fail(Error::invalid_probability);
			const auto x = internal::vector<N>(value);
			if (!detail::finite(x))
				return fail(Error::non_finite);
			if (p.value() == 0)
				for (std::size_t i = 0; i < N; ++i)
					if (x[i] != 0)
						return fail(Error::missing_support);
			return {};
		}
		[[nodiscard]] auto add(Value value, Weight p) noexcept -> std::expected<void, Error>
		{
			auto valid = probe(value, p);
			if (!valid)
				return valid;
			if (!(p.value() > 0))
				return fail(Error::invalid_probability);
			auto x = internal::vector<N>(value);
			for (std::size_t i = 0; i < N; ++i)
				x[i] /= p.value();
			if (!observations_.add(x))
				return fail(Error::non_finite);
			return {};
		}
		[[nodiscard]] auto estimate() const noexcept -> std::expected<Value, Error>
		{
			if (error_)
				return std::unexpected(*error_);
			const auto mean = observations_.mean();
			if (!mean)
				return std::unexpected(Error::empty);
			return internal::channels<N>(*mean);
		}
		[[nodiscard]] auto count() const noexcept
		{
			return observations_.count();
		}

	private:
		auto fail(Error err) noexcept -> std::unexpected<Error>
		{
			error_ = err;
			return std::unexpected(err);
		}
		probability::Support support_;
		statistics::Moments<N> observations_;
		std::optional<Error> error_;
	};
} // namespace almond::math::monte_carlo
