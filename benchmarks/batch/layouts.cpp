#include <benchmark/benchmark.h>
#include <stdexcept>

#include "fixtures.hpp"

namespace batch_lab
{
	namespace
	{
		using Point = g::Point<float>;
		using In = g::PointSetView<const float>;
		using Out = g::PointSetView<float>;
		constexpr Rows<float> rigid{{{0, -1, 0, 0.5f}, {1, 0, 0, -0.25f}, {0, 0, 1, -0.5f}}};

		struct Buffer
		{
			std::vector<Point> objects;
			std::vector<float> data;
			explicit Buffer(std::size_t n) : objects(n), data(3 * n) {}
			template <class T>
			auto view(std::string_view kind)
			{
				using V = g::PointSetView<T>;
				using S = am::StridedSpan<T>;
				const auto n = objects.size();
				if (kind == "aos")
					return V::from_aos(*V::AoS::make(std::span<typename V::AoS::element_type>{objects}, n));
				const auto step = kind == "stride3" ? 3U : 1U;
				auto axis = [&](std::size_t j)
				{
					return *S::make(std::span<T>{data}.subspan(j * (step == 3 ? 1 : n)), n, step);
				};
				return *V::from_soa({axis(0), axis(1), axis(2)});
			}
		};
		void apply(const g::Affine<float>& map, const In& in, const Out& out)
		{
			if (!am::batch::transform_points(map, in, out))
				throw std::runtime_error("invalid layout");
			benchmark::ClobberMemory();
		}
		void copy_points(const In& from, const Out& to)
		{
			for (std::size_t i = 0; i < from.size(); ++i)
				to.write(i, from.read(i));
			benchmark::ClobberMemory();
		}
		void chain(benchmark::State& state, std::string kind, int passes)
		{
			const auto n = static_cast<std::size_t>(state.range(0));
			Fixture<float> f(n);
			f.w.rows = rigid;
			const auto map = f.map();
			const auto external = kind == "soa" || kind == "stride3" ? kind : "aos";
			Buffer input(n), result(n), tmp(n);
			copy_points(f.source(), input.view<float>(external));
			const auto src = input.view<const float>(external);
			const auto dst = result.view<float>(external);
			const auto reread = result.view<const float>(external);
			const auto temp = tmp.view<float>("soa");
			const auto next = tmp.view<const float>("soa");
			const std::size_t tile = kind == "block64" ? 64 : 256;
			Buffer block(tile), last(n % tile);
			for (auto _ : state)
			{
				if (kind == "pack" || kind == "convert")
				{
					copy_points(src, temp);
					if (kind == "pack")
						for (int j = 0; j < passes; ++j)
							apply(map, next, temp);
					copy_points(next, dst);
				}
				else if (kind == "mixed" && passes > 1)
				{
					apply(map, src, temp);
					for (int j = 2; j < passes; ++j)
						apply(map, next, temp);
					apply(map, next, dst);
				}
				else if (kind.starts_with("block"))
				{
					for (std::size_t begin = 0; begin < n; begin += tile)
					{
						auto& chunk = (n - begin < tile) ? last : block;
						const auto local = chunk.view<float>("soa");
						const auto read = chunk.view<const float>("soa");
						for (std::size_t i = 0; i < local.size(); ++i)
							local.write(i, src.read(begin + i));
						for (int j = 0; j < passes; ++j)
							apply(map, read, local);
						for (std::size_t i = 0; i < local.size(); ++i)
							dst.write(begin + i, read.read(i));
					}
				}
				else if (kind == "compose")
				{
					auto total = map;
					for (int j = 1; j < passes; ++j)
						total = g::compose(map, total);
					apply(total, src, dst);
				}
				else
				{
					apply(map, src, dst);
					for (int j = 1; j < passes; ++j)
						apply(map, reread, dst);
				}
				benchmark::ClobberMemory();
			}
			for (std::size_t i = 0; i < n; ++i)
			{
				auto expected = ref::point(i);
				if (kind != "convert")
					for (int j = 0; j < passes; ++j)
						expected = {-expected[1] + 0.5, expected[0] - 0.25, expected[2] - 0.5};
				if (!ref::matches<float>(expected, reread.read(i).coordinates()))
					throw std::runtime_error("chain result mismatch");
			}
			state.SetLabel(kind);
			const auto actual = kind == "compose" ? 1 : kind == "convert" ? 0 : passes;
			state.counters["bytes_per_element"] = 24 * actual;
			state.counters["conversion_bytes"] =
				kind == "pack" || kind == "convert" || kind.starts_with("block") ? 48 : 0;
		}

		struct Metadata
		{
			std::size_t id;
			std::array<float, 12> material;
		};
		struct Object
		{
			Point point;
			float radius;
			Metadata extra;
		};
		struct Visible
		{
			std::size_t id;
			float x, property;
			auto operator==(const Visible&) const -> bool = default;
		};
		void scene(benchmark::State& state, Path path, bool aos)
		{
			const auto n = static_cast<std::size_t>(state.range(0));
			Fixture<float> f(n);
			f.w.rows = rigid;
			const auto map = f.map();
			const auto src = f.source();
			const auto dst = f.destination();
			std::vector<Metadata> cold(n);
			std::vector<Object> objects(n);
			std::vector<Visible> list(n), expected;
			std::vector<float> category(n), values(n), hidden(n, -100.f);
			for (std::size_t i = 0; i < n; ++i)
			{
				cold[i] = {3 * i + 7, {static_cast<float>(i % 113)}};
				objects[i] = {src.read(i), f.input[3][i], cold[i]};
			}
			auto classify = f.w;
			std::copy_n(f.w.output.begin(), 3, classify.input.begin());
			classify.output[0] = category.data();
			auto select = f.w;
			select.input[0] = f.w.output[0];
			select.input[1] = hidden.data();
			select.output[0] = values.data();
			std::size_t count = 0;
			for (auto _ : state)
			{
				count = 0;
				if (aos)
				{
					for (std::size_t i = 0; i < n; ++i)
					{
						const auto& obj = objects[i];
						const auto p = g::transform_point(map, obj.point);
						dst.write(i, p);
						const auto status = *g::classify(f.planes, p, obj.radius);
						category[i] = static_cast<float>(status);
						f.bits[i] = status != g::Visibility::outside;
						values[i] = f.bits[i] ? p.coordinates()[0] : hidden[i];
						if (f.bits[i])
							list[count++] = {obj.extra.id, values[i], obj.extra.material[0]};
					}
				}
				else
				{
					path.f32(Job::xyz, f.w);
					path.f32(Job::sphere, classify);
					for (std::size_t i = 0; i < n; ++i)
						f.bits[i] = category[i] != static_cast<float>(g::Visibility::outside);
					path.f32(Job::select, select);
					for (std::size_t i = 0; i < n; ++i)
						if (f.bits[i])
							list[count++] = {cold[i].id, values[i], cold[i].material[0]};
				}
				benchmark::ClobberMemory();
			}
			for (std::size_t i = 0; i < n; ++i)
			{
				const auto p = g::transform_point(map, src.read(i));
				const auto status = *g::classify(f.planes, p, objects[i].radius);
				const bool visible = status != g::Visibility::outside;
				if (!f.check(Job::xyz, i) || category[i] != static_cast<float>(status) || f.bits[i] != visible ||
				    values[i] != (visible ? p.coordinates()[0] : hidden[i]))
					throw std::runtime_error("wrong scene category, point or selection");
				if (visible)
					expected.push_back({objects[i].extra.id, p.coordinates()[0], objects[i].extra.material[0]});
			}
			if (count != expected.size() || !std::equal(expected.begin(), expected.end(), list.begin()))
				throw std::runtime_error("wrong visibility order");
			state.SetLabel(path.name);
			state.counters["visible"] = static_cast<double>(count);
		}
	} // namespace
	void register_layouts(const std::vector<Path>& paths)
	{
		auto sizes = [](auto* entry)
		{
			entry->Arg(257)->Arg(65536)->UseRealTime();
		};
		for (int passes : {1, 2, 3, 4, 8})
			for (const std::string kind :
			     {"aos", "soa", "stride3", "pack", "mixed", "block64", "block256", "compose", "convert"})
			{
				if (kind == "convert" && passes != 1)
					continue;
				const auto name = "lab/chain/f32/strict/k" + std::to_string(passes) + "/" + kind;
				sizes(benchmark::RegisterBenchmark(name.c_str(), chain, kind, passes));
			}
		sizes(benchmark::RegisterBenchmark("lab/scene/f32/strict/aos/cpp", scene, cpp(), true));
		for (auto path : paths)
			sizes(benchmark::RegisterBenchmark((std::string{"lab/scene/f32/strict/soa/"} + path.name).c_str(), scene,
			                                   path, false));
	}
} // namespace batch_lab
