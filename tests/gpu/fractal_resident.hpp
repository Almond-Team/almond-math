#pragma once

#include <cstring>

#include "almond/math/gpu/fractals.hpp"
#include "suite.hpp"

namespace gpu_tests
{
	namespace orbit = almond::math::gpu::fractals;
	struct Resident
	{
		orbit::Plan plan;
		std::array<Dispatch, 4> dispatches{};
		Words packed;
		Resident(orbit::Description shape, std::span<const orbit::Input> lanes)
			: plan(orbit::prepare(shape).value()), packed(plan.input_bytes / 4)
		{
			require(lanes.size() == shape.count && shape.count, "invalid orbit workload");
			auto header = plan.header;
			header.scale_x = header.scale_y = 1;
			require(plan.compatible(header) && plan.validate({1, 0, packed.size() * 4}, {2, 0, plan.output_bytes}),
			        "incompatible orbit ABI");
			std::memcpy(packed.data(), &header, sizeof(header));
			std::memcpy(packed.data() + 16, lanes.data(), lanes.size_bytes());
			for (unsigned i = 0; i < plan.count; ++i)
			{
				auto& pass = plan.passes[i];
				dispatches[i] = {static_cast<unsigned>(pass.phase), pass.groups};
			}
		}
		auto pipeline(const Path& path) const -> Pipeline
		{
			Pipeline p{path};
			p.resident = std::span{dispatches}.first(plan.count);
			return p;
		}
	};
} // namespace gpu_tests
