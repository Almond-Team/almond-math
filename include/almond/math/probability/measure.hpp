#pragma once

#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>

namespace almond::math::probability
{
	enum class Measure
	{
		counting,
		length,
		area,
		volume,
		solid_angle,
		normalized_haar
	};

	struct Support
	{
		std::uint64_t id, version;
		bool operator==(const Support&) const = default;
	};

	// Numeric values are shared with the measure conversion in Slang.
	enum class WeightStatus : std::uint32_t
	{
		inside = 0,
		outside = 1,
		singular = 2,
		invalid = 3,
		incompatible = 4,
		overflow = 5
	};

	template <Measure M, std::floating_point T = double>
	class Weight
	{
	public:
		static constexpr auto measure = M;
		using value_type = T;
		[[nodiscard]] static constexpr auto make(Support domain, T value) noexcept -> Weight
		{
			if (!(value >= 0 && value <= std::numeric_limits<T>::max()) || (M == Measure::counting && value > 1))
				return failure(domain, WeightStatus::invalid);
			return {domain, value, WeightStatus::inside};
		}
		[[nodiscard]] static constexpr auto outside(Support domain) noexcept -> Weight
		{
			return {domain, 0, WeightStatus::outside};
		}
		[[nodiscard]] static constexpr auto failure(Support domain, WeightStatus status) noexcept -> Weight
		{
			return {domain, 0,
			        status == WeightStatus::inside || status == WeightStatus::outside ? WeightStatus::invalid : status};
		}
		[[nodiscard]] constexpr auto support() const noexcept -> Support
		{
			return domain_;
		}
		[[nodiscard]] constexpr auto status() const noexcept -> WeightStatus
		{
			return status_;
		}
		[[nodiscard]] constexpr auto value() const noexcept -> T
		{
			return value_;
		}
		[[nodiscard]] constexpr auto valid() const noexcept -> bool
		{
			return status_ == WeightStatus::inside || status_ == WeightStatus::outside;
		}

	private:
		constexpr Weight(Support domain, T value, WeightStatus status) noexcept
			: domain_(domain), value_(value), status_(status)
		{}
		Support domain_;
		T value_;
		WeightStatus status_;
	};

	template <std::floating_point T = double>
	using Mass = Weight<Measure::counting, T>;
	template <Measure M, std::floating_point T = double>
	requires(M != Measure::counting)
	using Density = Weight<M, T>;

	template <Measure M, std::floating_point T = double>
	struct LogWeight
	{
		Support support;
		T value;
		WeightStatus status;
	};

	template <Measure M, std::floating_point T>
	[[nodiscard]] auto log_weight(Weight<M, T> w) noexcept -> LogWeight<M, T>
	{
		if (!w.valid())
			return {w.support(), std::numeric_limits<T>::quiet_NaN(), w.status()};
		return {w.support(), w.value() == 0 ? -std::numeric_limits<T>::infinity() : std::log(w.value()), w.status()};
	}

	template <class Value, Measure M, std::floating_point T = double>
	struct Sample
	{
		Value value;
		Weight<M, T> weight;
	};

	template <Measure M, std::floating_point T>
	[[nodiscard]] constexpr auto combine(Weight<M, T> a, Weight<M, T> b) noexcept -> Weight<M, T>
	{
		using W = Weight<M, T>;
		if (a.support() != b.support())
			return W::failure(a.support(), WeightStatus::incompatible);
		if (!a.valid())
			return a;
		if (!b.valid())
			return b;
		if (a.status() == WeightStatus::outside)
			return b;
		if (b.status() == WeightStatus::outside)
			return a;
		if (a.value() > std::numeric_limits<T>::max() - b.value())
			return W::failure(a.support(), WeightStatus::overflow);
		return W::make(a.support(), a.value() + b.value());
	}
} // namespace almond::math::probability
