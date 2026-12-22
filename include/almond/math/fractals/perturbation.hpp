#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>

#include "almond/math/numbers/extension.hpp"

namespace almond::math::fractals::zoom
{
	enum class Decision : std::uint32_t
	{
		budget,
		escaped,
		uncertain
	};
	template <class T>
	using Delta = numbers::Extension<T, -1>;
	template <class T>
	auto correction(Delta<T> anchor, Delta<T> dz, Delta<T> dc) -> Delta<T>
	{
		return (anchor * T(2) + dz) * dz + dc;
	}
	template <class T>
	struct Probe
	{
		std::uint32_t id;
		Decision status = Decision::uncertain;
		size_t index{};
		Delta<T> z{}, dz{};
		T trap = std::numeric_limits<T>::max(), error{};
	};
	template <std::floating_point T>
	[[nodiscard]] auto perturb(std::uint32_t id, std::span<const Delta<T>> anchors, Delta<T> dz, Delta<T> dc,
	                           size_t limit, auto&& observe, T carried = T{}) -> Probe<T>
	{
		Probe<T> r{id};
		auto mag = [](Delta<T> x)
		{
			return std::hypot(x.real, x.imaginary);
		};
		auto normal = [](Delta<T> x)
		{
			return (x.real == 0 || std::isnormal(x.real)) && (x.imaginary == 0 || std::isnormal(x.imaginary));
		};
		if (!(carried >= 0) || !normal(dz) || !normal(dc))
			return r;
		constexpr T unit = T(16) * std::numeric_limits<T>::epsilon();
		r.error = carried + unit * mag(dz);
		for (size_t i = 0; i < anchors.size(); ++i)
		{
			auto a = anchors[i];
			r.index = i;
			r.dz = dz;
			r.z = a + dz;
			auto d = mag(r.z);
			auto uncertainty = r.error + unit * (mag(a) + mag(dz));
			if (!normal(a) || !normal(dz) || !std::isfinite(d + uncertainty) || std::abs(d - T(2)) <= uncertainty ||
			    (uncertainty > 0 && d <= uncertainty))
				return r;
			r.trap = std::min(r.trap, d);
			observe(i, r.z);
			if (d > 2 || i == limit)
			{
				r.status = d > 2 ? Decision::escaped : Decision::budget;
				return r;
			}
			r.error = (2 * d + r.error) * r.error + unit * ((2 * mag(a) + mag(dz)) * mag(dz) + mag(dc));
			dz = correction(a, dz, dc);
		}
		return r;
	}
} // namespace almond::math::fractals::zoom
