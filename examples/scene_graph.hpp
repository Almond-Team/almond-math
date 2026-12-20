#pragma once
#include <memory>
#include <span>
#include <vector>

#include "almond/math/batch.hpp"
#include "almond/math/geometry/spatial_queries.hpp"
#include "almond/math/graph.hpp"

namespace almond::math::examples::scene
{
	using View = geometry::PointSetView<const float>;
	using Points = std::vector<geometry::Point<float>>;
	using Planes = geometry::FrustumPlanes<float, void>;
	using Affine = geometry::Affine<float>;
	using Mask = std::vector<geometry::Visibility>;
	struct Visible
	{
		std::size_t id;
		float value;
		auto operator==(const Visible&) const -> bool = default;
	};
	using List = std::vector<Visible>;
	inline auto view(std::span<const geometry::Point<float>> points) -> View
	{
		return View::from_aos(*View::AoS::make(points, points.size()));
	}
	inline auto box(float limit) -> Planes
	{
		Planes result{};
		for (std::size_t k = 0; k < 6; ++k)
		{
			result.planes.at(k).at({k / 2}) = k % 2 == 0 ? 1.f : -1.f;
			result.planes.at(k)[3] = limit;
		}
		return result;
	}
	inline auto translation() -> Affine
	{
		return geometry::to_affine(geometry::Rigid<float>{
			linalg::UnitQuat<float>::identity(), geometry::Displacement<float>{linalg::make_vec(1.f, 0.f, 0.f)}});
	}
	inline auto transform(const View& input, const Affine& map) -> std::expected<Points, graph::Error>
	{
		Points points(input.size());
		using Output = geometry::PointSetView<float>;
		auto dest = Output::from_aos(*Output::AoS::make(std::span{points}, points.size()));
		if (!batch::transform_points(map, input, dest))
			return std::unexpected(graph::Error::domain);
		return points;
	}
	inline auto visibility(const Points& points, const Planes& planes) -> std::expected<Mask, graph::Error>
	{
		Mask mask;
		mask.reserve(points.size());
		for (const auto& p : points)
		{
			auto v = geometry::classify(planes, p);
			if (!v)
				return std::unexpected(graph::Error::domain);
			mask.push_back(*v);
		}
		return mask;
	}
	inline auto select_visible(const Points& points, const Mask& mask, std::size_t base)
		-> std::expected<List, graph::Error>
	{
		const auto count = points.size();
		if (mask.size() != count)
			return std::unexpected(graph::Error::shape);
		auto bits = std::make_unique<bool[]>(count);
		std::vector<float> x(count), hidden(count), output(count);
		for (std::size_t i = 0; i < count; ++i)
		{
			bits[i] = mask[i] != geometry::Visibility::outside;
			x[i] = points[i].coordinates()[0];
		}
		if (!batch::select(*StridedSpan<const bool>::make(std::span<const bool>{bits.get(), count}, count),
		                   *StridedSpan<const float>::make(std::span<const float>{x}, count),
		                   *StridedSpan<const float>::make(std::span<const float>{hidden}, count),
		                   *StridedSpan<float>::make(std::span{output}, count)))
			return std::unexpected(graph::Error::domain);
		List result;
		for (std::size_t i = 0; i < count; ++i)
			if (bits[i])
				result.push_back({base + i, output[i]});
		return result;
	}
	struct Block
	{
		graph::Port<View> source;
		graph::Port<Points> positions;
		graph::Port<Mask> mask;
		graph::Port<List> visible;
	};
	inline auto block(graph::Recorder& recorder, graph::Port<Affine> map, graph::Port<Planes> planes, std::size_t base)
		-> Block
	{
		auto source = recorder.input<View>("coordinates");
		auto positions = recorder.apply<Points>("transform", transform, source, map);
		auto mask = recorder.apply<Mask>("visibility", visibility, positions, planes);
		auto visible = recorder.apply<List>(
			"select",
			[base](const Points& p, const Mask& m)
			{
				return select_visible(p, m, base);
			},
			positions, mask);
		return {source, positions, mask, visible};
	}
} // namespace almond::math::examples::scene
