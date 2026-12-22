#include <complex>

#include "almond/math/fractals/perturbation.hpp"
#include "almond/math/gpu/fractal_zoom.hpp"
#include "fractal_cases.hpp"

namespace gpu_tests
{
	void fractal_zoom(Suite& suite, const std::string& kind)
	{
		namespace api = almond::math::gpu::fractals;
		using namespace almond::math::fractals::zoom;
		const auto path = "precise-column/" + kind + "/fractal_zoom.spv";
		constexpr unsigned count = 65;
		std::array<api::ZoomInput, count> samples{};
		std::array<api::Pair, 10> anchors{};
		std::array<Delta<float>, 10> table{};
		for (unsigned j = 0; j < 5; ++j)
		{
			float z = j % 2 ? -1.f : 0.f;
			anchors[j + 5] = {z, 0};
			table[j + 5] = {z, 0};
		}
		for (unsigned i = 0; i < count; ++i)
		{
			auto k = i % 5;
			samples[i] = {i + 85,      k == 3 ? 5u : 0u,        5,
			              i ? 4u : 1u, {k == 1 ? 0.f : .5f, 0}, {k == 2 ? 0.f : k == 4 ? 1.f : .25f, 0}};
		}
		auto p = api::prepare_zoom(samples, anchors).value();
		api::Range a{1, 0, p.words.size() * 4}, b{2, 0, p.output_bytes};
		require(p.validate(a, b) && !p.validate(a, {1, 0, b.capacity}) && !p.validate(a, {2, 0, b.capacity - 1}),
		        "zoom range");
		std::cout << "fractal\t" << path << "\t65\tprobes\n";
		auto out = suite.run({suite.root / path}, p.words, 8 * count, count);
		for (unsigned i = 0; i < count; ++i)
		{
			auto s = samples[i];
			auto cpu = perturb<float>(s.id, std::span(table).subspan(s.base, 5), {s.dz.real, 0}, {s.dc.real, 0},
			                          s.limit, [](auto, auto) {});
			std::complex<double> z{s.dz.real, 0}, c{(s.base ? -1. : 0.) + s.dc.real, 0};
			double trap = std::abs(z);
			unsigned step = 0;
			while (step < s.limit && std::abs(z) <= 2)
			{
				z = z * z + c;
				++step;
				trap = std::min(trap, std::abs(z));
			}
			std::array<double, 8> ref{double(s.id),
			                          double(std::abs(z) > 2),
			                          double(step),
			                          trap,
			                          z.real(),
			                          z.imag(),
			                          z.real() - table[s.base + step].real,
			                          z.imag()};
			std::array<double, 8> actual{double(cpu.id), double(cpu.status), double(cpu.index), cpu.trap,
			                             cpu.z.real,     cpu.z.imaginary,    cpu.dz.real,       cpu.dz.imaginary};
			for (unsigned k = 0; k < 8; ++k)
			{
				auto word = out[8 * i + k];
				suite.check({"fractal-zoom-" + std::to_string(k), kind + "/probes",
				             k < 3 ? Rule::category : Rule::numeric, 1e-5, 1e-5},
				            i, actual[k], k < 3 ? double(word) : double(std::bit_cast<float>(word)), ref[k]);
			}
		}
	}
} // namespace gpu_tests
