#include "almond/math/gpu/fft.hpp"
#include "fourier_cases.hpp"
namespace almond::math::tests
{
	auto fft_schedule() -> bool
	{
		using namespace gpu::fft;
		Limits caps{};
		caps.groups = {4, 16, 128};
		caps.contiguous = 16;
		caps.strided = 8;
		caps.alignment = 256;
		Description d{{64, 16, 2}, 2};
		auto p = Plan::make(d, caps).value();
		auto budget = p.workspace_bytes();
		if (!budget || Plan::make(d, caps, {}, {}, budget - 1) || !Plan::make(d, caps, {}, {}, budget) ||
		    p.result().slot != Slot::output || p.result().bytes != 32768)
			return false;
		Bindings ranges{};
		for (U i = 0; i < 6; i++)
		{
			auto v = p.lifetime(Slot(i));
			if (v.last >= p.passes().size() || v.first > v.last || v.offset % caps.alignment != 0)
				return false;
			ranges[i] = {i, 0, v.bytes};
		}
		if (!p.validate(ranges, caps))
			return false;
		for (U i = 0; i < 6; i++)
		{
			auto bad = ranges;
			--bad[i].bytes;
			if (p.validate(bad, caps))
				return false;
			bad[i].bytes++;
			bad[i].offset = UINT64_MAX - 255;
			if (bad[i].bytes >= 256 && p.validate(bad, caps))
				return false;
		}
		auto bad = ranges;
		bad[1].buffer = 2;
		if (p.validate(bad, caps))
			return false;
		bool grid = false, visible = false;
		for (std::size_t i = 0; i < p.passes().size(); i++)
		{
			auto& pass = p.passes()[i];
			if (pass.grid[2] > 1)
				grid = true;
			if (Bytes(pass.grid[0]) * pass.grid[1] * pass.grid[2] < pass.params.groups)
				return false;
			for (auto& u : pass.bindings)
				if (u.bytes > p.lifetime(u.slot).bytes)
					return false;
			if (i >= 2 && !std::ranges::any_of(p.dependencies(),
			                                   [&](Edge e)
			                                   {
												   return e.from == i - 1 && e.to == i &&
												          e.slot == pass.bindings[0].slot &&
												          e.before == Access::write && e.after == Access::read;
											   }))
				return false;
		}
		for (auto e : p.dependencies())
			if (e.to == Edge::external && e.slot == Slot::output)
				visible = true;
		if (!visible || !grid)
			return false;
		for (auto badcaps : {0, 1, 2, 3, 4, 5})
		{
			auto b = caps;
			switch (badcaps)
			{
				case 0:
					b.bindings = 3;
					break;
				case 1:
					b.push_bytes = 95;
					break;
				case 2:
					b.local_bytes = 16383;
					break;
				case 3:
					b.group_width = 32;
					break;
				case 4:
					b.groups = {1, 1, 1};
					break;
				default:
					b.range = 32767;
			}
			if (Plan::make(d, b) || p.validate(ranges, b))
				return false;
		}
		caps.device[0] = 1;
		if (p.validate(ranges, caps) || Plan::make({{UINT32_MAX, UINT32_MAX, 1}}, caps) ||
		    Plan::make(d, caps, View{{1, 32, 1, 1}}))
			return false;
		auto blue = Plan::make({{257, 1, 1}}, caps).value();
		return std::ranges::any_of(blue.passes(),
		                           [](auto& pass)
		                           {
									   return pass.kernel == Kernel::multiply && pass.params.padded == 525;
								   });
	}
} // namespace almond::math::tests
