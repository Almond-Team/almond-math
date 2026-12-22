#include "almond/math/gpu/fft.hpp"
#include "fourier_cases.hpp"
namespace almond::math::tests
{
	auto fft_schedule() -> bool
	{
		using namespace gpu::fft;
		Limits caps{};
		// Packed blocks need fewer groups. Force a nontrivial z dimension even on the pack pass.
		caps.groups = {4, 8, 128};
		caps.contiguous = 16;
		caps.strided = 8;
		caps.alignment = 256;
		Description d{{64, 16, 2}, 2};
		d.fuse_io = false;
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
		// Every supported local length must fit one 1024-pair bank. When an
		// invocation handles multiple butterflies it must stay on the same row.
		for (U n = 2; n <= 1024; ++n)
		{
			auto left = n;
			for (U r : {2u, 3u, 5u, 7u})
				while (left % r == 0)
					left /= r;
			if (left != 1)
				continue;
			const auto local = Plan::make({{n, 1, 1}, 67}, {}).value();
			auto it = std::ranges::find(local.passes(), Kernel::stockham, &Pass::kernel);
			if (it == local.passes().end())
				return false;
			const auto [period, size, previous, stride, flags, stages, rows] = it->block_constants();
			if (period != n || size != n || previous != 1 || stride != 1 || !stages || stages >> 16 || rows == 0 ||
			    rows * n > 1024 || it->params.groups != (67 + rows - 1) / rows)
				return false;
			U product = 1;
			for (U codes = stages; codes; codes >>= 4)
			{
				U r = codes & 15u;
				if (r < 2 || r > 9 || (rows * (n / r) > 64 && 64 % rows != 0))
					return false;
				product *= r;
			}
			if (product != n)
				return false;
		}
		for (auto kind : {spectral::Transform::r2c, spectral::Transform::c2r})
		{
			Description image{{64, 9, 1}};
			image.transform.kind = kind;
			if (kind == spectral::Transform::c2r)
				image.transform.direction = spectral::Direction::inverse;
			auto packed = Plan::make(image, {}).value();
			auto has_rows = [](const Plan& plan)
			{
				return std::ranges::count(plan.passes(), Kernel::real_rows, &Pass::kernel) == 1;
			};
			image.compact_real = false;
			auto full = Plan::make(image, {}).value();
			if (!has_rows(packed) || has_rows(full) || packed.workspace_bytes() >= full.workspace_bytes() ||
			    packed.result().bytes != full.result().bytes ||
			    packed.lifetime(Slot::input).bytes != full.lifetime(Slot::input).bytes)
				return false;
			image.compact_real = true;
			image.batch = 3;
			if (has_rows(*Plan::make(image, {})))
				return false;
			image.shape[1] = 10;
			if (!has_rows(*Plan::make(image, {})))
				return false;
		}
		// A 256-lane workgroup can overwrite shared memory in place only
		// when every interior butterfly fits one simultaneous read.
		Limits wide{};
		wide.group_width = 256;
		wide.contiguous = 2048;
		for (U n = 2; n <= 2048; ++n)
		{
			U left = n;
			for (auto r : {2u, 3u, 5u, 7u})
				while (left % r == 0)
					left /= r;
			if (left != 1)
				continue;
			auto plan = Plan::make({{n, 1, 1}}, wide).value();
			for (const auto& step : plan.passes())
			{
				if (step.workgroup_size != 256)
					continue;
				const auto& a = step.params;
				if (a.radix != n || a.length != n || a.stride != 1 || !a.aux)
					return false;
				U product = 1;
				for (U codes = a.aux; codes; codes >>= 4)
				{
					const U r = codes & 15u;
					if (r < 2 || r > 9)
						return false;
					if ((step.kernel == Kernel::short_line || (product != 1 && codes > 15)) && n / r > 256)
						return false;
					product *= r;
				}
				if (product != n)
					return false;
			}
		}
		for (auto n : {1536u, 1920u, 2048u})
		{
			auto fast = Plan::make({{n, 8, 1}}, wide).value();
			auto fallback = wide;
			fallback.group_width = 128;
			auto slow = Plan::make({{n, 8, 1}}, fallback).value();
			if (fast.passes().size() != 3 || fast.passes()[1].workgroup_size != 256 ||
			    fast.passes()[1].bindings[3].access != Access::read_write ||
			    fast.passes().back().bindings[1].slot != Slot::output ||
			    std::ranges::any_of(slow.passes(),
			                        [](const auto& step)
			                        {
										return step.workgroup_size > 128;
									}))
				return false;
		}
		// Avoid serializing a standalone packed real line into one large workgroup.
		for (auto n : {2048u, 3072u, 3840u, 4096u})
		{
			for (auto kind : {spectral::Transform::r2c, spectral::Transform::c2r})
			{
				Description line{{n, 1, 1}};
				line.transform.kind = kind;
				if (kind == spectral::Transform::c2r)
					line.transform.direction = spectral::Direction::inverse;
				const auto parallel = Plan::make(line, wide).value();
				line.balanced = false;
				const auto single = Plan::make(line, wide).value();
				if (parallel.passes().size() != 5 || single.passes().size() != 4 ||
				    parallel.passes()[2].params.length != n / 2 || parallel.passes()[2].params.groups <= 1 ||
				    parallel.result().bytes != single.result().bytes)
					return false;
			}
		}
		Description prime{{257, 1, 1}};
		const auto fused = Plan::make(prime, caps).value();
		if (std::ranges::any_of(fused.passes(),
		                        [](const auto& pass)
		                        {
									return pass.kernel == Kernel::multiply;
								}) ||
		    std::ranges::count_if(fused.passes(),
		                          [](const auto& pass)
		                          {
									  return pass.kernel == Kernel::stockham && (pass.params.flags & 64u);
								  }) != 1)
			return false;
		prime.fuse_phase = false;
		auto blue = Plan::make(prime, caps).value();
		return std::ranges::any_of(blue.passes(),
		                           [](auto& pass)
		                           {
									   return pass.kernel == Kernel::multiply && pass.params.padded == 525;
								   });
	}
} // namespace almond::math::tests
