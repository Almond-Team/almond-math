#pragma once
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string_view>

namespace gs_reference
{
	enum class Status
	{
		ok,
		invalid,
		unavailable
	};
	struct Example
	{
		std::string_view id;
		std::array<double, 4> input;
		double expected;
		Status status = Status::ok;
	};
	inline constexpr std::array cases{Example{"GS02", {2, 1, 3}, 3},
	                                  Example{"GS03", {2, 1, 2, 1}, 0.7165313105737893},
	                                  Example{"GS04", {1, 2, 2}, 2},
	                                  Example{"GS06", {1, .25, .6}, .4672804698428429},
	                                  Example{"GS07", {1, 1, .5}, .513417119032592},
	                                  Example{"GSND", {3, 2}, 6},
	                                  Example{"GSAL", {0}, .5},
	                                  Example{"GSSH", {1}, .28209479177387814},
	                                  Example{"GSZ", {8, .25}, 2},
	                                  Example{"GSERR", {std::numeric_limits<double>::infinity()}, 0, Status::invalid}};
	inline constexpr auto checksum() -> std::uint64_t
	{
		std::uint64_t h = 0x4753;
		for (auto& c : cases)
		{
			for (char ch : c.id)
				h = (h ^ static_cast<unsigned char>(ch)) * 1099511628211ULL;
			for (double x : c.input)
				h = (h ^ std::bit_cast<std::uint64_t>(x)) * 1099511628211ULL;
		}
		return h;
	}
	template <class T>
	auto matches(const Example& c, std::string_view id, T x, Status status = Status::ok) -> bool
	{
		if (id != c.id || status != c.status || status == Status::unavailable)
			return false;
		if (status == Status::invalid)
			return true;
		const bool fp32 = sizeof(T) == 4;
		return std::isfinite(x) &&
		       std::abs(double(x) - c.expected) <= (fp32 ? 3e-6 : 2e-12) + (fp32 ? 3e-5 : 2e-11) * std::abs(c.expected);
	}
} // namespace gs_reference
