#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "almond/math/gpu/packing.hpp"
#include "almond/math/numbers/fixed_accumulation.hpp"

namespace
{
	using namespace almond::math::numbers;
	using A = FixedAccumulator;
	using enum AccumulationError;
	constexpr auto boundaries() -> bool
	{
		constexpr double tiny = std::numeric_limits<double>::denorm_min();
		constexpr double inf = std::numeric_limits<double>::infinity();
		if (A::make(0x1p61, 4, 1.).error() != unsafe_scale || A::make(1., 1, .3) || A::make(1., 0, 0.) ||
		    A::make(inf, 1) || A::make(-1., 1) || A::make(1., 1, -tiny) || A::make(1., 1, inf))
			return false;
		auto empty = A::make(0., 0);
		if (!empty || empty->add(0.) || !empty->merge(*empty) || empty->count() || empty->units())
			return false;
		auto small = A::make(tiny, 1, tiny);
		if (!small || !small->add(-tiny) || small->units() != -1 || small->exponent() != -1074)
			return false;
		auto p = A::make(1., 4);
		if (!p || p->exponent() != -60 || p->add(inf) || p->add(-2.) || !p->add(1.) || p->merge(*A::make(1., 4, 1.)) ||
		    p->units() != (1ll << 60) || p->count() != 1)
			return false;
		if (!p->merge(*p) || !p->merge(*p) || p->add(0.) || p->merge(*p))
			return false;
		return p->count() == 4 && p->units() == (1ll << 62);
	}
	static_assert(boundaries());

	auto uses() -> bool
	{
		using namespace almond::math::gpu;
		auto centroid = *A::make(10., 4);
		for (double x : {-9., 5.125, 7., -2.125})
			if (!centroid.add(x))
				return false;
		if (centroid.value() / static_cast<double>(centroid.count()) != .25)
			return false;
		auto coordinate = *A::make(1024., 1, .125);
		if (!coordinate.add(-1.3125) || coordinate.units() != -10 || std::floor(-1.3125 / .125) != -11.)
			return false;
		auto weights = pack_normalized<2>({.5f, .5f}, Normalization::unorm);
		auto offsets = pack_normalized<2>({-1.f, 1.f}, Normalization::snorm);
		if (!weights || !offsets || *weights != 0x80008000u || *offsets != 0x7fff8001u)
			return false;
		const auto w = unpack_normalized<2>(*weights, Normalization::unorm);
		if (w[0] + w[1] <= 1.f || w[0] / (w[0] + w[1]) != .5f)
			return false;
		constexpr std::uint32_t phase = 0xffffffffu;
		static_assert(phase + 1u == 0 && phase + 0x9e3779b9u == 0x9e3779b8u);
		return true;
	}
} // namespace

auto fixed_accumulation() -> bool
{
	auto plan = *A::make(1., 4, .25);
	std::array<double, 4> values{-.125, .125, .25, .375};
	auto terms = plan;
	for (const auto v : values)
	{
		const auto before = terms.units();
		if (!terms.add(v) || terms.units() - before != (v == .375 ? 2 : v == .25 ? 1 : 0))
			return false;
	}
	do
	{
		auto direct = plan;
		for (auto v : values)
			if (!direct.add(v))
				return false;
		if (direct.units() != 3 || direct.value() != .75 ||
		    std::abs(direct.value() - .625) > std::ldexp(static_cast<double>(direct.count()), direct.error_exponent()))
			return false;
		for (std::size_t split = 0; split <= values.size(); ++split)
		{
			auto a = plan, b = plan;
			for (std::size_t i = 0; i < values.size(); ++i)
				if (!(i < split ? a : b).add(values.at(i)))
					return false;
			auto reversed = b;
			if (!reversed.merge(a) || !a.merge(b) || a.units() != direct.units() || reversed.units() != a.units() ||
			    a.count() != 4 || a.exponent() != -2)
				return false;
		}
	}
	while (std::next_permutation(values.begin(), values.end()));
	return uses();
}
