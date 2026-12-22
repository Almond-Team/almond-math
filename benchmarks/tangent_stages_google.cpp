#include <benchmark/benchmark.h>

#include "../src/geometry/mikk_triangles.hpp"
#include "../tests/cases/mikk_reference.hpp"
#include "../tests/cases/numerical_cost.hpp"
#include "almond/math/geometry/tangent_indices.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// psapi.h depends on the Win32 declarations above.
#include <psapi.h>
#endif

namespace
{
	using namespace almond::math;
	using namespace almond::math::geometry;
	namespace ref = almond::math::tests::mikk;
	constexpr unsigned squares = 1024;
	constexpr unsigned corners = squares * 6;

	struct Mesh
	{
		std::vector<Point<>> positions;
		std::vector<Normal<>> normals;
		std::vector<unsigned> indices;
		std::vector<linalg::Vec2<float>> uv;

		explicit Mesh(unsigned percent)
		{
			ref::Square square;
			for (unsigned k = 0; k < squares; ++k)
			{
				for (unsigned j = 0; j < 4; ++j)
				{
					positions.emplace_back(linalg::make_vec(square.x[j] + static_cast<float>(2 * (k % 32)),
					                                        square.y[j] + static_cast<float>(2 * (k / 32)), 0.f));
					normals.emplace_back(square.normals[j]);
				}
				for (unsigned j = 0; j < 6; ++j)
				{
					indices.push_back(4 * k + square.ids[j]);
					uv.push_back(square.uv[j]);
					if (j >= 3 && k % 4 < percent / 25)
						uv.back()[0] += 2;
				}
			}
		}
		auto prepare(std::pmr::memory_resource& memory) const
		{
			const auto view = PointSetView<const float>::from_aos(
				*StridedSpan<const Point<>>::make(std::span{positions}, positions.size()));
			const auto surface = *MeshView<float>::make(view, std::span{indices});
			return TangentInput<>::make(surface, ref::channel<fields::Site::vertex, Normal<>>(normals),
			                            ref::channel<fields::Site::corner, linalg::Vec2<float>>(uv), 1, memory);
		}
	};
	enum class Stage
	{
		direct,
		triangles,
		prepare,
		generate,
		split
	};
	template <Stage stage>
	void measure(benchmark::State& state)
	{
		auto& heap = *std::pmr::get_default_resource();
		const auto percent = static_cast<unsigned>(state.range(0));
		const Mesh mesh{percent};
		const auto input = mesh.prepare(heap);
		std::vector<tangents::Result> raw(corners);
		std::vector<FullTangent<>> full(corners);
		if (!input || !generate_tangents(*input, std::span{full}))
		{
			state.SkipWithError("invalid test mesh");
			return;
		}
		ref::Reference direct{input->corners(), raw};
		std::vector<tangents::Result> candidate(corners);
		if (!direct.run(true) || !tangents::detail::triangle_frames(input->corners(), candidate, heap) ||
		    candidate != raw)
		{
			state.SkipWithError("triangle kernel differs from MikkTSpace");
			return;
		}
		auto run = [&](std::pmr::memory_resource& resource)
		{
			if constexpr (stage == Stage::direct)
				return direct.run(true);
			if constexpr (stage == Stage::triangles)
				return tangents::detail::triangle_frames(input->corners(), candidate, resource);
			if constexpr (stage == Stage::prepare)
				return mesh.prepare(resource);
			if constexpr (stage == Stage::generate)
				return generate_tangents(*input, std::span{full}, DegenerateTangent::reject, resource);
			if constexpr (stage == Stage::split)
				return split_tangent_vertices(*input, full, resource);
		};
		tests::numerical::Counts counts{};
		tests::numerical::Workspace memory{counts};
		const bool ok = static_cast<bool>(run(memory));
		if (!ok || counts.live != 0)
		{
			state.SkipWithError("phase failed or leaked");
			return;
		}
		for (auto _ : state)
		{
			auto result = run(heap);
			benchmark::DoNotOptimize(result);
			benchmark::ClobberMemory();
		}
		state.SetItemsProcessed(state.iterations() * corners);
		state.counters["corners"] = corners;
		state.counters["adapter_allocations"] = static_cast<double>(counts.allocations);
		state.counters["adapter_peak_bytes"] = static_cast<double>(counts.peak);
#ifdef _WIN32
		PROCESS_MEMORY_COUNTERS counters{};
		if (K32GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)))
			state.counters["process_peak_bytes"] = static_cast<double>(counters.PeakWorkingSetSize);
#endif
	}

	template <bool Native>
	void connected(benchmark::State& state)
	{
		auto& heap = *std::pmr::get_default_resource();
		const auto input = ref::grid(static_cast<unsigned>(state.range(0)), true);
		std::vector<tangents::Result> raw(input.size()), candidate(input.size());
		ref::Reference direct{input, raw};
		if (!direct.run(true) || !tangents::detail::triangle_frames(input, candidate, heap) || candidate != raw)
		{
			state.SkipWithError("connected mesh differs from MikkTSpace");
			return;
		}
		for (auto _ : state)
		{
			const bool ok = Native ? direct.run(true) : tangents::detail::triangle_frames(input, candidate, heap);
			benchmark::DoNotOptimize(ok);
			benchmark::ClobberMemory();
		}
		state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(input.size()));
		state.counters["corners"] = static_cast<double>(input.size());
	}

	BENCHMARK_TEMPLATE(connected, true)->Name("tangents/grid/direct")->Arg(32)->Arg(128);
	BENCHMARK_TEMPLATE(connected, false)->Name("tangents/grid/triangles")->Arg(32)->Arg(128);
	BENCHMARK_TEMPLATE(measure, Stage::direct)->Name("tangents/direct")->Arg(0)->Arg(50)->Arg(100);
	BENCHMARK_TEMPLATE(measure, Stage::triangles)->Name("tangents/triangles")->Arg(0)->Arg(50)->Arg(100);
	BENCHMARK_TEMPLATE(measure, Stage::prepare)->Name("tangents/prepare")->Arg(0)->Arg(50)->Arg(100);
	BENCHMARK_TEMPLATE(measure, Stage::generate)->Name("tangents/generate")->Arg(0)->Arg(50)->Arg(100);
	BENCHMARK_TEMPLATE(measure, Stage::split)->Name("tangents/split")->Arg(0)->Arg(50)->Arg(100);
} // namespace
