#include "almond/math/gpu/fractals.hpp"
#include "cases.hpp"

namespace almond::math::tests
{
	auto fractal_schedule() -> bool
	{
		namespace f = gpu::fractals;
		using enum f::Error;
		auto empty = f::prepare({0, 0, 0});
		if (!empty || empty->count || !empty->validate({}, {}))
			return false;
		const auto plan = f::prepare({65, 64, 256, 7, 9, 10, 20});
		if (!plan || plan->count != 4 || plan->passes[2].phase != f::Phase::resume || !plan->passes[2].barrier ||
		    plan->passes[2].groups != 2 || plan->density.offset + plan->density.bytes != plan->output_bytes)
			return false;
		const f::Range src{2, 0, plan->input_bytes}, dst{3, 16, plan->output_bytes};
		if (!plan->validate(src, dst) ||
		    plan->validate(src, {3, 16, dst.capacity - 1}) != std::unexpected(short_buffer) ||
		    plan->validate(src, {2, 16, dst.capacity}) != std::unexpected(overlap) ||
		    plan->validate(src, {3, 4, dst.capacity}) != std::unexpected(alignment) ||
		    plan->validate(src, dst, 0) != std::unexpected(version))
			return false;
		auto changed = plan->header;
		changed.limit = 512;
		changed.min_x = -2;
		if (!plan->compatible(changed))
			return false;
		changed.active_offset++;
		if (plan->compatible(changed))
			return false;
		f::Limits caps;
		caps.storage_atomic_add = false;
		return !f::prepare({65, 1, 1}, caps) && !f::prepare({2, 3, 2}) &&
		       !f::prepare({1, 1, 1, UINT32_MAX, UINT32_MAX}) && f::prepare({65, 256, 256})->count == 2;
	}
} // namespace almond::math::tests
