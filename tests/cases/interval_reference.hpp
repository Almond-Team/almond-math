#pragma once
#include <array>
#include <cstddef>
#include <span>

namespace almond::math::tests::ranges
{
	enum class Method
	{
		almond,
		boost_interval
	};
	struct Input
	{
		double x, y, c;
	};
	struct Enclosure
	{
		double lo, hi;
	};
	inline constexpr std::size_t count = 257;
	using Inputs = std::array<Input, count>;
	using Outputs = std::array<Enclosure, count>;
	auto samples() -> Inputs;
	auto evaluate(Method, const Inputs&, Outputs&) -> bool;
	auto verify() -> bool;
} // namespace almond::math::tests::ranges
