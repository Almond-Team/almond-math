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
			for (float extent : {2.f, 4.f})
			{
				auto box = scene::box(extent);
				if (!run.set(planes, box) || !run.run(std::array{data.mask.node, data.visible.node}))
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
			}
			return run.evaluations(data.positions.node) == 1 && run.evaluations(data.mask.node) == 2;
		}
	} // namespace
	auto graph_scene() -> bool
	{
		constexpr std::size_t count = 17;
		scene::Points data;
		std::array<float, count> x{}, zero{};
		for (std::size_t i = 0; i < count; ++i)
		{
			x.at(i) = static_cast<float>(i) - 8;
			data.emplace_back(linalg::make_vec(x.at(i), 0.f, 0.f));
		}
		auto xs = *StridedSpan<const float>::make(std::span<const float>{x}, count);
		auto ys = *StridedSpan<const float>::make(std::span<const float>{zero}, count);
		auto soa = *scene::View::from_soa({xs, ys, ys});
		using Output = geometry::PointSetView<float>;
		auto alias = Output::from_aos(*Output::AoS::make(std::span{data}.subspan(1), count - 1));
		auto overlap =
			batch::transform_points(scene::translation(), scene::view(std::span{data}.first(count - 1)), alias);
		return !overlap && overlap.error().kind == batch::BatchErrorKind::overlap && check_scene(scene::view({})) &&
		       check_scene(scene::view(data)) && check_scene(soa);
	}
} // namespace almond::math::tests
