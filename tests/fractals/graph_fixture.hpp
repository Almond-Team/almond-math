#pragma once

#include "almond/math/dynamics/graph.hpp"
#include "almond/math/fractals/quadratic.hpp"
#include "almond/math/numbers/extension.hpp"

namespace almond::math::tests::orbits
{
	using namespace dynamics;
	using C = numbers::Complex<double>;
	using Values = std::vector<double>;
	using Tile = Block<C>;

	inline auto julia(C c, Seeds<C> seeds, Request request, const Tile& prefix)
	{
		const Recurrence map{[](C x, C, StepIndex)
		                     {
								 return x;
							 },
		                     fractals::Quadratic{}};
		return compute_block(seeds, request, prefix, map, c,
		                     [](C x, StepIndex)
		                     {
								 if (!std::isfinite(x.real) || !std::isfinite(x.imaginary))
									 return Criteria{false, false, false, Fault::nonfinite};
								 return Criteria{false, x.real * x.real + x.imaginary * x.imaginary > 4.};
							 });
	}
	inline auto project(const Tile& tile, double scale) -> Values
	{
		Values out;
		for (const auto& lane : tile.lanes)
			out.push_back(lane.value.last ? scale * lane.value.last->real : 0.);
		return out;
	}
	inline auto sum(const Values& input) -> double
	{
		double total = 0.;
		for (double v : input)
			total += v;
		return total;
	}
	struct Handles
	{
		graph::Port<C> parameter;
		graph::Port<Seeds<C>> input;
		graph::Port<Request> request;
		graph::Port<Tile> prefix;
		graph::Port<double> scale;
		BlockPorts<C, Values, double> ports;
	};
	inline auto build(graph::Recorder& recorder) -> Handles
	{
		const auto p = recorder.input<C>("Julia c");
		const auto prep = recorder.apply<C>(
			"prepare",
			[](C c) -> std::expected<C, graph::Error>
			{
				if (!std::isfinite(c.real) || !std::isfinite(c.imaginary))
					return std::unexpected(graph::Error::domain);
				return c;
			},
			p);
		const auto seeds = recorder.input<Seeds<C>>("samples");
		const auto request = recorder.input<Request>("iterations");
		const auto prefix = recorder.input<Tile>("prefix");
		const auto scale = recorder.input<double>("projection");
		return {p,
		        seeds,
		        request,
		        prefix,
		        scale,
		        record_block<C, Values, double>(recorder, prep, seeds, request, prefix, scale, julia, project, sum)};
	}
	inline auto bind_tile(graph::Execution& run, Handles h, Seeds<C> input, StepIndex limit) -> bool
	{
		return run.set(h.parameter, C{-1.}) && run.set_borrowed(h.input, input, graph::Version{1, 1}) &&
		       run.set(h.request, Request{{1, 1}, input.size(), limit}) && run.set(h.prefix, {}) &&
		       run.set(h.scale, 2.);
	}
} // namespace almond::math::tests::orbits
