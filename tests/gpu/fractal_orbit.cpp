#include <algorithm>
#include <array>

#include "fractal_cases.hpp"
#include "fractal_resident.hpp"

namespace gpu_tests
{
	void fractal_orbit(Suite& suite, const std::string& kind)
	{
		constexpr unsigned count = 65;
		const auto path = "precise-column/" + kind + "/fractal_orbit.spv";
		std::array<orbit::Input, count> records{};
		std::array<orbit::State, count> reference{};
		for (const std::string mode : {"whole", "split", "finished"})
		{
			const bool empty = mode == "finished", split = mode != "whole";
			for (unsigned i = 0; i < count; ++i)
			{
				orbit::Input item{};
				item.id = 1000 + i;
				item.degree = 2;
				item.channels = 7;
				item.c = {i % 2 ? 1.f : 2.f, 0};
				if (!empty && i == 0)
					item.c = {-1, 0};
				if (!empty && i == 64)
				{
					item.map = orbit::Map::phoenix;
					item.c = {-.5f, 0};
					item.weight = {.5f, 0};
					item.z = item.previous = {1, 0};
					item.threshold = 4;
				}
				records[i] = item;
			}
			Resident job{{count, split ? 64u : 256u, 256, 4, 1, 3, 10}, records};
			const auto& header = job.plan.header;
			const auto key = kind + "/" + mode;
			std::cout << "fractal\t" << path << '\t' << count << '\t' << mode << '\n';
			auto data = suite.run(job.pipeline(suite.root / path), job.packed, job.plan.output_bytes / 4, count);
			auto check = [&](std::string name, unsigned i, double expected, double actual)
			{
				suite.check({"fractal-orbit-" + name, key, Rule::category}, i, expected, actual, expected);
			};
			const auto active = header.active_offset;
			const auto live = split && !empty ? 2u : 0u;
			check("active", 0, live, data[active]);
			if (live)
			{
				check("first", 0, 0, std::min(data[active + 1], data[active + 2]));
				check("last", 0, 64, std::max(data[active + 1], data[active + 2]));
			}
			for (unsigned i = 0; i < count; ++i)
			{
				const bool running = !empty && (i == 0 || i == 64);
				orbit::State s{};
				std::memcpy(&s, data.data() + 32 * i, sizeof(s));
				const auto steps = running ? 256u : (i % 2 ? 3u : 2u);
				check("id", i, 1000 + i, s.id);
				check("status", i, running ? 0 : 2, static_cast<unsigned>(s.status));
				check("step", i, steps, s.index);
				check("calls", i, steps, s.transitions);
				check("x", i, running ? (i == 0 ? 0 : 1) : (i % 2 ? 5 : 6), s.z.real);
				check("prev", i, running ? (i == 0 ? -1 : 1) : 2, s.previous.real);
				check("y", i, 0, s.z.imaginary);
				check("layout", i, 1, s.version_tag);
				if (!split)
					reference[i] = s;
				else if (!empty)
					check("same", i, 1, std::memcmp(&s, &reference[i], offsetof(orbit::State, reserved)) == 0);
			}
			for (unsigned i = 0; i < 12; ++i)
			{
				const auto expected = i == 2 ? (empty ? 33 : 31) : i == 5 || i == 6 ? 32 : 0;
				check("bin", i, expected, data[header.density_offset + i]);
			}
			check("overflow", 0, 0, data[header.density_offset + 12]);
		}
	}
} // namespace gpu_tests
