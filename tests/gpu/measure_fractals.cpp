#include "../fractals/workloads.hpp"
#include "fractal_resident.hpp"

namespace gpu_tests
{
	void measure_flame(Suite& suite);
	void measure_spatial(Suite& suite);
	void measure_projection(Suite& suite);
	void measure_fractals(Suite& suite)
	{
		measure_flame(suite);
		measure_spatial(suite);
		measure_projection(suite);
		using namespace almond::math::tests::orbits;
		for (auto kind : {"source", "ir"})
			for (auto w : {Work::fast, Work::long_orbit, Work::mixed})
			{
				std::vector<orbit::Input> lanes(count);
				for (unsigned i = 0; i < count; ++i)
				{
					auto& lane = lanes[i];
					lane.id = i;
					lane.degree = 2;
					lane.c = {early(w, i) ? 1.f : 0.f, 1.f};
				}
				Resident job{{count, limit, limit}, lanes};
				const auto program = job.pipeline(suite.root / "precise-column" / kind / "fractal_orbit.spv");
				unsigned sample = 0;
				suite.host.repeat(program, job.packed.size(), job.plan.output_bytes / 4, count,
				                  {1, 9,
				                   [&](Words& words)
				                   {
									   words = job.packed;
								   },
				                   [&](const Words& words, const Times& t)
				                   {
									   std::uint64_t transitions = 0;
									   for (unsigned i = 0; i < count; ++i)
									   {
										   const auto j = i * 32;
										   const auto short_path = early(w, i);
										   require(words[j] == i && words[j + 1] == (short_path ? 2 : 0) &&
										               words[j + 2] == (short_path ? 2 : limit) &&
										               std::bit_cast<float>(words[j + 4]) ==
										                   (short_path ? 1.f : -1.f) &&
										               std::bit_cast<float>(words[j + 5]) == (short_path ? 3.f : 1.f),
										           "measured orbit mismatch");
										   transitions += words[j + 20];
									   }
									   require(transitions == expected(w), "measured transition count");
									   std::cout << "orbit-us\t" << kind << '\t' << static_cast<int>(w) << '\t'
					                             << sample++ << '\t' << transitions << '\t' << t.setup << '\t'
					                             << t.upload << '\t' << t.submit << '\t' << t.wait << '\t' << t.read
					                             << '\t' << t.exchange << '\t' << t.gpu.value_or(-1) << '\n';
								   }});
			}
	}
} // namespace gpu_tests
