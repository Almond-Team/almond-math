#pragma once
#include <bit>

#include "almond/math/gpu/fft.hpp"
namespace almond::math::examples
{
	/// The example accepts a dense, unscaled forward C2C plan with fuse_io=false. Both application
	/// passes reuse its store pipeline with a new source, destination and gain.
	template <class Record, class Transition, class AppPass>
	void spectrum_chain(const gpu::fft::Plan& plan, Record record, Transition transition, AppPass app)
	{
		using namespace gpu::fft;
		auto gain = [&](float value, bool before)
		{
			for (auto step : plan.passes())
				if (step.kernel == Kernel::store)
				{
					step.params.scale = std::bit_cast<U>(value);
					app(step, before);
				}
		};
		gain(2.f, true);
		for (std::size_t i = 0; i < plan.passes().size(); i++)
		{
			for (const auto& edge : plan.dependencies())
				if (edge.to == i && (edge.from != Edge::external || edge.slot == Slot::input))
					transition(edge);
			record(plan.passes()[i]);
		}
		for (const auto& edge : plan.dependencies())
			if (edge.to == Edge::external)
				transition(edge);
		gain(.25f, false);
	}
} // namespace almond::math::examples
