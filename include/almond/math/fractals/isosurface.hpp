#pragma once

#include <array>
#include <functional>
#include <vector>

#include "almond/math/fractals/distance.hpp"
#include "almond/math/geometry/aabb.hpp"

namespace almond::math::fractals
{
	struct IsoOptions
	{
		unsigned depth = 5;
		double level = 0;
		std::uint64_t nodes = 1000000, probes = 1000000, triangles = 1000000;
		unsigned depth_budget = 20;
	};
	struct IsoSurface
	{
		std::vector<linalg::Vec3<double>> points;
		std::vector<std::array<std::size_t, 3>> faces;
		std::uint64_t visited{}, samples{}, pruned{}, resolved{}, unresolved{};
	};
	using IsoField = std::function<FieldValue<double>(linalg::Vec3<double>)>;
	/// Linked through almond-math-discrete. A signed distance permits certified pruning of full cells.
	[[nodiscard]] auto extract(const geometry::Aabb<double>& box, const IsoField& field, IsoOptions options = {})
		-> std::expected<IsoSurface, NumericError>;
} // namespace almond::math::fractals
