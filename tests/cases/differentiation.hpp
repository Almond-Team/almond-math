#pragma once

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "comparison.hpp"

namespace almond::math::tests::cases
{
	template <std::floating_point T>
	struct CameraSample
	{
		std::array<T, 3> point{2, -1, 4}, direction{1, 0, 1};
		std::array<T, 4> calibration{2, 4, 1, 2};
		std::array<T, 2> observation{10, 24}, residual{2, -1};
		std::array<T, 3> screen{12, 23, T{0.5}};
		std::array<T, 2> jvp{T{0.25}, T{-0.25}};
		std::array<T, 3> vjp{1, 1, T{-0.25}};
	};

	struct DerivativeKey
	{
		std::string dataset, mode;
		std::size_t sample{}, component{};
		std::vector<std::size_t> variables;
		auto operator==(const DerivativeKey&) const -> bool = default;
	};

	struct DerivativeResult
	{
		DerivativeKey key;
		std::string status;
		std::optional<double> value;
	};

	enum class Mismatch
	{
		none,
		key,
		status,
		availability,
		non_finite,
		tolerance
	};

	template <std::floating_point T>
	auto compare_derivative(const DerivativeResult& expected, const DerivativeResult& actual,
	                        double absolute = 32 * std::numeric_limits<T>::epsilon(),
	                        double relative = 64 * std::numeric_limits<T>::epsilon()) -> Mismatch
	{
		if (expected.key != actual.key)
			return Mismatch::key;
		if (expected.status != actual.status)
			return Mismatch::status;
		if (expected.value.has_value() != actual.value.has_value())
			return Mismatch::availability;
		if (!expected.value)
			return Mismatch::none;
		if (!std::isfinite(*expected.value) || !std::isfinite(*actual.value))
			return Mismatch::non_finite;
		const Case rule{expected.key.dataset, expected.key.mode, Rule::numeric, absolute, relative};
		return rule.accepts(*actual.value, *expected.value) ? Mismatch::none : Mismatch::tolerance;
	}
} // namespace almond::math::tests::cases
