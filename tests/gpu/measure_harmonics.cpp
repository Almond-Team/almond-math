#include <chrono>

#include "../cases/harmonics.hpp"
#include "../cases/sh_workload.hpp"
#include "suite.hpp"

namespace gpu_tests
{
	void measure_harmonics(Suite& s)
	{
		using namespace almond::math;
		namespace h = harmonics;
		using Clock = std::chrono::steady_clock;
		for (auto name : {std::string{"eval"}, std::string{"rotate"}, std::string{"project"}})
		{
			const bool rotate = name == "rotate", project = name == "project";
			const auto begin = Clock::now();
			const auto r = h::rotation();
			std::vector<double> data;
			if (rotate)
			{
				const auto plan = sh::Rotation::make(3, r).value();
				data.assign(plan.blocks().begin(), plan.blocks().end());
			}
			else if (!project)
			{
				auto c = h::coefficients();
				data.assign(c.begin(), c.end());
			}
			const auto prepare = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
			const std::size_t n = rotate ? h::count * 16 : project ? h::count / 64 * 16 : h::count;
			std::vector<double> expected(n);
			for (unsigned i = 0; i < h::count; ++i)
			{
				const auto d = h::direction(i);
				if (!rotate)
					for (unsigned j = 0; j < 3; ++j)
						data.push_back(d.coordinates()[j]);
				if (project)
					data.push_back(h::weight * h::signal(d));
				else if (!rotate)
					expected[i] = h::signal(d);
				if (rotate || project)
					for (unsigned l = 0; l <= 3; ++l)
						for (int m = -int(l); m <= int(l); ++m)
						{
							const auto k = *sh::index(l, m);
							const auto value = h::reference(d, l, m);
							if (rotate)
							{
								data.push_back(value);
								expected[16uz * i + k] = h::reference(h::D{r.apply(d.coordinates())}, l, m);
							}
							else
								expected[16uz * (i / 64) + k] += h::weight * h::signal(d) * value;
						}
			}
			for (const auto kind : {"source", "ir"})
			{
				const Pipeline p{s.root / "precise-column" / kind / ("measure_sh_" + name + ".spv")};
				unsigned iteration = 0;
				auto pack = [&](Words& in)
				{
					for (std::size_t i = 0; i < data.size(); ++i)
						in[i] = std::bit_cast<unsigned>(static_cast<float>(data[i]));
				};
				auto check = [&](const Words& out, const Times& t)
				{
					std::array<double, 16> sums{};
					const auto start = Clock::now();
					if (project)
						for (std::size_t k = 0; k < out.size(); ++k)
							sums[k % 16] += std::bit_cast<float>(out[k]);
					const auto fold =
						project ? std::chrono::duration<double, std::micro>(Clock::now() - start).count() : 0.;
					double worst = 0;
					std::size_t index = 0;
					std::array<double, 16> reference{};
					for (std::size_t k = 0; k < n; ++k)
					{
						const auto actual = std::bit_cast<float>(out[k]);
						const auto error = std::abs(expected[k] - actual);
						require(std::isfinite(actual) && error <= 2e-6 + 2e-5 * std::abs(expected[k]),
						        "SH throughput result mismatch");
						if (error > worst)
						{
							worst = error;
							index = k;
						}
						if (project)
							reference[k % 16] += expected[k];
					}
					if (project)
						for (unsigned k = 0; k < 16; ++k)
							require(std::abs(sums[k] - reference[k]) < 2e-6 + 2e-5 * std::abs(reference[k]),
							        "SH reduction mismatch");
					std::cout << "sh-time\t" << kind << '\t' << name << '\t' << iteration++ << '\t' << prepare << '\t'
					          << t.setup << '\t' << t.upload << '\t' << t.submit << '\t' << t.wait << '\t' << t.read
					          << '\t' << t.gpu.value_or(-1) << '\t' << fold << '\t' << t.exchange + fold << '\t'
					          << worst << '\t' << index << '\t' << n << '\t' << (data.size() + n) * 4 << '\n';
				};
				s.host.repeat(p, data.size(), n, h::count, {1, 17, pack, check});
				require(iteration == 17, "incomplete SH series");
			}
		}
	}
} // namespace gpu_tests
