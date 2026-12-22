#pragma once

#include <span>
#include <vector>

#include "almond/math/fractals/power_maps.hpp"

namespace almond::math::fractals
{
	enum class Retention
	{
		history,
		replay
	};
	struct Band
	{
		dynamics::StepIndex first, end;
		std::uint32_t channel;
	};

	template <class T>
	struct Visit
	{
		std::uint64_t id;
		dynamics::StepIndex step;
		std::uint32_t channel;
		numbers::Complex<T> z;
		friend bool operator==(const Visit&, const Visit&) = default;
	};

	struct Selection
	{
		dynamics::Stop stop;
		dynamics::StepIndex first_exit_or_limit, replayed, visits;
		std::optional<std::uint32_t> channel;
	};

	/// One band gives Buddhabrot. Multiple non-overlapping bands give Nebulabrot.
	/// Emit the strict interior of the path, excluding both x0 and the first escaped point.
	template <class Source, class Emit>
	[[nodiscard]] auto visits(std::uint64_t id, const Source& parameter, dynamics::StepIndex limit,
	                          std::span<const Band> bands, Retention mode, Emit&& emit)
		-> std::expected<Selection, dynamics::Fault>
	{
		using namespace dynamics;
		using C = std::remove_cvref_t<std::invoke_result_t<const Source&, std::uint64_t>>;
		using T = typename C::base_type;
		StepIndex end = 0;
		for (auto b : bands)
		{
			if (b.first >= b.end || b.first < end)
				return std::unexpected(Fault::invalid_parameters);
			end = b.end;
		}
		const auto c = parameter(id);
		std::vector<C> history;
		const auto orbit = power_orbit(PowerMap::mandelbrot, c, limit, C{}, 2,
		                               [&](C z, StepIndex i, Stop stop)
		                               {
										   if (mode == Retention::history && i && stop == Stop::budget)
											   history.push_back(z);
									   })
		                       .orbit;
		Selection result{orbit.stop, orbit.index, 0, 0, {}};
		if (orbit.stop != Stop::escaped)
			return result;
		for (auto b : bands)
			if (b.first <= orbit.index && orbit.index < b.end)
				result.channel = b.channel;
		if (!result.channel)
			return result;
		C z{};
		if (mode == Retention::replay && parameter(id) != c)
			return std::unexpected(Fault::invalid_parameters);
		for (StepIndex i = 1; i < orbit.index; ++i)
		{
			if (mode == Retention::replay)
			{
				z = z * z + c;
				++result.replayed;
			}
			else
				z = history[static_cast<std::size_t>(i - 1)];
			std::invoke(emit, Visit<T>{id, i, *result.channel, z});
			++result.visits;
		}
		return result;
	}
} // namespace almond::math::fractals
