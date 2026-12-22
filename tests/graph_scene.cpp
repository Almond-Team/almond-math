#include "../examples/scene_graph.hpp"
#include "runtime_cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		namespace scene = examples::scene;
		auto check_scene(scene::View view) -> bool
		{
			graph::Recorder recording;
			auto map = recording.constant("translation", scene::translation());
			auto planes = recording.input<scene::Planes>("planes");
			const auto data = scene::block(recording, map, planes, 100);
			graph::Execution run(recording.finish().value());
			run.set_budget(65536);
			if (!run.set_borrowed(data.source, view, graph::Version{1, 0}))
				return false;
			const std::array outputs{data.mask.node, data.visible.node};
			for (float extent : {2.f, 4.f})
			{
				auto box = scene::box(extent);
				if (!run.set(planes, box) || !run.run(outputs))
					return false;
				scene::Mask expected;
				scene::List ids;
				for (std::size_t i = 0; i < view.size(); ++i)
				{
					const auto p = geometry::transform_point(scene::translation(), view.read(i));
					const auto v = geometry::classify(box, p);
					if (!v)
						return false;
					expected.push_back(*v);
					if (*v != geometry::Visibility::outside)
						ids.push_back({100 + i, p.coordinates()[0]});
				}
				if (run.read(data.mask) != expected || run.read(data.visible) != ids)
					return false;
				const auto before = run.statistics();
				if (!run.run(outputs) || run.statistics().evaluations != before.evaluations ||
				    run.statistics().hits <= before.hits || run.read(data.mask) != expected ||
				    run.read(data.visible) != ids)
					return false;
			}
			return run.evaluations(data.positions.node) == 1 && run.evaluations(data.mask.node) == 2 &&
			       run.evaluations(data.visible.node) == 2;
		}
	} // namespace
	auto graph_scene() -> bool
	{
		constexpr std::size_t count = 17;
		scene::Points data;
		std::array<float, count> x{}, y{}, z{};
		for (std::size_t i = 0; i < count; ++i)
		{
			x.at(i) = static_cast<float>(i % 8) - 2;
			y.at(i) = static_cast<float>(i % 5) - 1;
			z.at(i) = static_cast<float>(i % 3) - 1;
			data.emplace_back(linalg::make_vec(x.at(i), y.at(i), z.at(i)));
		}
		// Include a visible last lane just beyond a full 16-point block.
		for (const auto size : std::array<std::size_t, 5>{0, 1, 15, 16, count})
		{
			const auto channel = [size](std::span<const float> values)
			{
				return StridedSpan<const float>::make(values.first(size), size).value();
			};
			auto soa = scene::View::from_soa({channel(x), channel(y), channel(z)});
			if (!soa || !check_scene(scene::view(std::span{data}.first(size))) || !check_scene(*soa))
				return false;
		}
		using Output = geometry::PointSetView<float>;
		auto alias = Output::from_aos(*Output::AoS::make(std::span{data}.subspan(1), count - 1));
		auto overlap =
			batch::transform_points(scene::translation(), scene::view(std::span{data}.first(count - 1)), alias);
		return !overlap && overlap.error().kind == batch::BatchErrorKind::overlap && check_scene(scene::view({}));
	}
} // namespace almond::math::tests
