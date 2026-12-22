#include <chrono>
#include <cstring>

#include "almond/math/gpu/fractal_spatial.hpp"
#include "fractal_cases.hpp"

namespace gpu_tests
{
	namespace
	{
		using namespace almond::math;
		using namespace fractals;
		using Input = gpu::fractals::SpatialInput;
		using Result = std::array<double, 16>;
		auto fixtures(unsigned count, unsigned budget) -> std::vector<Input>
		{
			std::vector<Input> records(count);
			const auto axis =
				geometry::UnitDirection<float>::make(geometry::Direction<float>{linalg::make_vec(1.f, 0.f, 0.f)})
					.value();
			for (unsigned i = 0; i < count; ++i)
			{
				const unsigned k = i % 8;
				const auto x = k == 7 ? linalg::make_vec(-2.f, 0.f, 0.f) :
				                        linalg::make_vec(.25f + float(i % 7) / 64, -.125f, .1875f);
				const auto ray = geometry::Ray<float>::make(geometry::Point<float>{x}, axis).value();
				SpatialField<float> field{{Family3(k % 7), 2, 2, .5f, 1, .125f}, 2};
				records[i] = gpu::fractals::pack_spatial(9000 + i, field, ray, {0, 4, .0001f, budget, 4}).value();
				if (k == 7)
					records[i].family = 7;
			}
			return records;
		}
		auto pack(std::span<const Input> records) -> Words
		{
			Words data(records.size_bytes() / 4);
			std::memcpy(data.data(), records.data(), records.size_bytes());
			return data;
		}
		template <class T>
		auto cpu(const Input& r) -> Result
		{
			auto xyz = [](const auto& a)
			{
				return linalg::make_vec(T(a[0]), T(a[1]), T(a[2]));
			};
			auto x = xyz(r.origin);
			const auto ray =
				geometry::Ray<T>::make(geometry::Point<T>{x},
				                       geometry::UnitDirection<T>::make(geometry::Direction<T>{xyz(r.axis)}).value())
					.value();
			const auto q = r.julia;
			SpatialField<T> f{
				{Family3(r.family), r.power, r.factor, r.inner, r.outer, r.slice, {q[0], q[1], q[2], q[3]}},
				r.limit,
				r.bailout};
			const MarchOptions<T> opts{r.begin, r.end, r.tolerance, r.steps, r.refinements};
			const bool sphere = r.family == 7;
			auto hit = sphere ? march(ray, SphereField<T>{}, opts) : march(ray, f, opts);
			auto state = f.map.start(x);
			T estimate = linalg::length(x) - 1;
			unsigned steps = 0;
			if (!sphere)
			{
				auto a = f.map.probe(x, f.limit, f.bailout).value();
				state = a.state;
				estimate = a.estimate;
				steps = a.steps;
			}
			return {double(r.id),
			        0,
			        double(steps),
			        double(hit.samples),
			        state.xyz[0],
			        state.xyz[1],
			        state.xyz[2],
			        state.w,
			        state.stretch,
			        estimate,
			        hit.t,
			        hit.distance,
			        double(hit.refined),
			        double(hit.stop),
			        double(hit.result),
			        1};
		}
		auto channel(const Words& data, unsigned i, unsigned k) -> double
		{
			unsigned word = data[16 * i + k];
			return k >= 4 && k <= 11 ? double(std::bit_cast<float>(word)) : double(word);
		}
		auto test_case(std::string key, unsigned k) -> Case
		{
			return {"fractal-spatial-" + std::to_string(k), key, k >= 4 && k <= 11 ? Rule::numeric : Rule::category,
			        4e-5, 1e-4};
		}
	} // namespace
	void fractal_spatial(Suite& suite, const std::string& kind)
	{
		const auto path = "precise-column/" + kind + "/fractal_spatial.spv";
		constexpr unsigned count = 137;
		const auto records = fixtures(count, 3);
		std::cout << "fractal\t" << path << "\t" << count << "\tfields\n";
		const auto data = suite.run({suite.root / path}, pack(records), count * 16, count);
		for (unsigned i = 0; i < count; ++i)
		{
			auto a = cpu<float>(records[i]), b = cpu<double>(records[i]);
			for (unsigned k = 0; k < 16; ++k)
				suite.check(test_case(kind + "/fields", k), i, a[k], channel(data, i, k), b[k]);
		}
	}

	void measure_spatial(Suite& suite)
	{
		constexpr unsigned count = 4097;
		for (auto kind : {"source", "ir"})
			for (unsigned budget : {0u, 3u})
			{
				const auto records = fixtures(count, budget);
				std::vector<Result> expected(count), actual(count);
				for (unsigned i = 0; i < count; ++i)
					expected[i] = cpu<double>(records[i]);
				const auto path = suite.root / "precise-column" / kind / "fractal_spatial.spv";
				unsigned iteration = 0;
				suite.host.repeat({path}, count * 32, count * 16, count,
				                  {1, 9,
				                   [&](Words& words)
				                   {
									   std::memcpy(words.data(), records.data(), records.size() * sizeof(Input));
								   },
				                   [&](const Words& data, const Times& t)
				                   {
									   const auto start = std::chrono::steady_clock::now();
									   for (unsigned i = 0; i < count; ++i)
										   actual[i] = cpu<float>(records[i]);
									   const auto us = std::chrono::duration<double, std::micro>(
														   std::chrono::steady_clock::now() - start)
									                       .count();
									   unsigned steps = 0;
									   for (unsigned k = 0; k < 16; ++k)
									   {
										   auto c = test_case(kind, k);
										   for (unsigned i = 0; i < count; ++i)
										   {
											   if (k == 3)
												   steps += unsigned(expected[i][k]);
											   require(c.passes(actual[i][k], channel(data, i, k), expected[i][k]),
											           "spatial measurement mismatch");
										   }
									   }
									   std::cout << "spatial-us\t" << kind << '\t' << budget << '\t' << iteration++
					                             << '\t' << count << '\t' << steps << '\t' << us << '\t' << t.setup
					                             << '\t' << t.upload << '\t' << t.submit << '\t' << t.wait << '\t'
					                             << t.read << '\t' << t.exchange << '\t' << t.gpu.value_or(-1) << '\n';
								   }});
			}
	}
} // namespace gpu_tests
