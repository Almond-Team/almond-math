#include <chrono>
#include <format>

#include "almond/math/ga/cga3.hpp"
#include "almond/math/ga/ega3.hpp"
#include "almond/math/ga/pga3.hpp"
#include "almond/math/geometry/camera.hpp"
#include "almond/math/gpu/packing.hpp"
#include "almond/math/sampling.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	namespace
	{
		using Clock = std::chrono::steady_clock;
		constexpr unsigned elements = 16384, warmup = 2, repetitions = 9;
		auto elapsed(Clock::time_point start) -> double
		{
			return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
		}
		auto summary(std::vector<double> samples) -> std::string
		{
			if (samples.empty())
				return "unavailable";
			std::ranges::sort(samples);
			return std::format("{:.3f}/{:.3f}/{:.3f}", samples[4], samples[2], samples[6]);
		}
		auto bits(float x) -> unsigned
		{
			return std::bit_cast<unsigned>(x);
		}
		template <typename Action>
		void measure(Suite& suite, const char* name, Action action, bool exact = false)
		{
			const Pipeline pipeline{suite.root / "precise-column" / "ir" / (std::string("measure_") + name + ".spv")};
			std::vector<float> data(elements);
			Words cpu(elements), input(elements);
			for (unsigned i = 0; i < elements; ++i)
				data[i] = static_cast<float>(i % 256) / 256;
			std::vector<double> cpuTime, pack, upload, submit, gpu, wait, read, cycle;
			for (unsigned iteration = 0; iteration < warmup + repetitions; ++iteration)
			{
				auto start = Clock::now();
				std::ranges::transform(data, cpu.begin(), action);
				auto reference = elapsed(start);
				start = Clock::now();
				std::ranges::transform(data, input.begin(), bits);
				auto packed = elapsed(start);
				Times t;
				const auto result = suite.host.run(pipeline, input, elements, elements, &t);
				auto full = elapsed(start);
				if (iteration >= warmup)
				{
					cpuTime.push_back(reference);
					pack.push_back(packed);
					upload.push_back(t.upload);
					submit.push_back(t.submit);
					wait.push_back(t.wait);
					read.push_back(t.read);
					cycle.push_back(full);
					if (t.gpu)
						gpu.push_back(*t.gpu);
				}
				const Case rule{name, "measurement"};
				for (unsigned j = 0; j < elements; ++j)
					require(exact ? cpu[j] == result[j] :
					                rule.accepts(std::bit_cast<float>(result[j]), std::bit_cast<float>(cpu[j])),
					        name);
			}
			std::cout << "measure\t" << name << '\t' << elements << '\t' << warmup << '\t' << repetitions << '\t'
			          << summary(cpuTime) << '\t' << summary(pack) << '\t' << summary(upload) << "\tno-separate-copy\t"
			          << summary(submit) << '\t' << summary(gpu) << '\t' << summary(wait) << '\t' << summary(read)
			          << '\t' << summary(cycle) << '\n';
		}
	} // namespace
	void measurements(Suite& s)
	{
		namespace g = almond::math::geometry;
		namespace l = almond::math::linalg;
		namespace ga = almond::math::ga;
		namespace gpu = almond::math::gpu;
		namespace sample = almond::math::sampling;
		auto vec = [](float x)
		{
			return l::make_vec(x, .25f, -2.f);
		};
		g::Affine<> a{};
		a.linear(0, 0) = 2;
		a.linear(0, 1) = 1;
		a.linear(1, 1) = 3;
		a.linear(1, 2) = 1;
		a.linear(2, 2) = 4;
		a.translation = g::Displacement<>{l::make_vec(1.f, 2.f, 3.f)};
		measure(s, "affine",
		        [&](float x)
		        {
					return bits(g::transform_point(a, g::Point<>{vec(x)}).coordinates()[0]);
				});
		a.linear(0, 1) = 0;
		a.linear(1, 2) = 0;
		const auto normal = *g::normal_matrix(a);
		measure(s, "normal",
		        [&](float x)
		        {
					return bits(l::try_normalize(l::apply(normal, vec(x)))->at({0}));
				});
		constexpr g::ClipConvention clip{g::Handedness::right, g::DepthRange::zero_to_one, g::DepthOrder::forward};
		const auto projection = *g::perspective<clip, void>(g::Frustum<float>{-1, 1, -1, 1, 1, 10});
		measure(
			s, "camera",
			[&](float x)
			{
				return bits(
					g::project(projection, g::Point<>{vec(x)}, {10, 20, 800, 600, g::ScreenY::down})->coordinates()[0]);
			});
		measure(
			s, "pack",
			[](float x)
			{
				return *gpu::pack_normalized(std::array{x, .5f, .25f, 1.f}, gpu::Normalization::unorm);
			},
			true);
		measure(
			s, "sample",
			[](float x)
			{
				return sample::sample_word({3, bits(x), 2, 1});
			},
			true);
		auto q = *l::UnitQuat<>::from_quat({1, 0, 0, 1});
		g::Rigid<> rigid{q, g::Displacement<>{l::make_vec(2.f, 3.f, 4.f)}};
		ga::ega3::Rotor<> rotor{q};
		auto motor = *ga::pga3::Motor<>::make(rigid);
		auto sim = *g::Similarity<>::make(rigid, 2);
		auto conformal = *ga::cga3::ConformalMap<float>::from_similarity(sim);
		measure(s, "ega",
		        [&](float x)
		        {
					return bits(apply(rotor, g::Direction<>{vec(x)}).coordinates()[1]);
				});
		measure(s, "pga",
		        [&](float x)
		        {
					return bits(apply(motor, *ga::pga3::Point<>::make(vec(x)))->cartesian()->coordinates()[1]);
				});
		measure(s, "cga",
		        [&](float x)
		        {
					auto p = *ga::cga3::Point<>::make(g::Point<>{vec(x)});
					return bits(std::get<ga::cga3::Point<>>(*apply(conformal, p)).cartesian().coordinates()[1]);
				});
	}
} // namespace gpu_tests
