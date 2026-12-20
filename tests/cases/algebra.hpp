#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

namespace almond::math::tests::cases
{
	template <std::floating_point T>
	struct AlgebraObservation
	{
		std::string_view id, status;
		std::vector<T> components;
	};

	template <std::floating_point T>
	struct AlgebraCase
	{
		std::string_view source;
		std::vector<T> input;
		AlgebraObservation<double> expected;
		double absolute = 32 * std::numeric_limits<T>::epsilon(), relative = 64 * std::numeric_limits<T>::epsilon();
	};

	/// Match by identity, not output order. Each expected sample must have exactly one observation.
	template <std::floating_point T>
	auto verify_algebra(std::span<const AlgebraCase<T>> expected, std::span<const AlgebraObservation<T>> actual) -> bool
	{
		if (expected.empty() || expected.size() != actual.size())
			return false;
		for (const auto& sample : expected)
		{
			const auto& ref = sample.expected;
			if (sample.source.empty() || ref.id.empty() || ref.status.empty() ||
			    !(sample.absolute >= 0 && sample.relative >= 0) || !std::isfinite(sample.absolute + sample.relative))
				return false;
			if (std::ranges::count_if(expected,
			                          [&](const auto& c)
			                          {
										  return c.expected.id == ref.id;
									  }) != 1 ||
			    std::ranges::count(actual, ref.id, &AlgebraObservation<T>::id) != 1)
				return false;
			const auto& result = *std::ranges::find(actual, ref.id, &AlgebraObservation<T>::id);
			if (result.status != ref.status ||
			    !std::ranges::equal(result.components, ref.components,
			                        [&](double value, double target)
			                        {
										return std::isfinite(value) && std::isfinite(target) &&
										       std::abs(value - target) <=
										           sample.absolute + sample.relative * std::abs(target);
									}))
				return false;
		}
		return true;
	}
} // namespace almond::math::tests::cases
