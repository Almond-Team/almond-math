#pragma once

#include "almond/math/probability/pushforward.hpp"
#include "almond/math/sampling/surface_attributes.hpp"

namespace almond::math::examples
{
	/// Single visible planar emitter. Winding defines its emitting side.
	struct LightSample
	{
		geometry::Direction<double> incoming;
		double radiance;
		probability::Density<probability::Measure::solid_angle> density;
	};

	[[nodiscard]] inline auto sample_light(const sampling::SurfaceTable<>& table,
	                                       const geometry::MeshView<double>& mesh, discrete::Revisions revision,
	                                       geometry::AttributeView<fields::Site::vertex, const double> emission,
	                                       geometry::Point<double> receiver, probability::Support directions,
	                                       double choice, double u, double v) noexcept
		-> std::expected<LightSample, NumericError>
	{
		auto draw = table.sample(mesh, revision, choice, u, v);
		if (!draw)
			return std::unexpected(draw.error());
		const auto& hit = draw->value;
		auto le = sampling::interpolate(hit, emission);
		if (!le || !std::isfinite(*le) || *le < 0)
			return std::unexpected(NumericError::invalid_argument);
		const auto xyz = mesh.vertices(hit.face);
		const auto n =
			linalg::try_normalize(linalg::cross((xyz[1] - xyz[0]).coordinates(), (xyz[2] - xyz[0]).coordinates()));
		const auto ray = (hit.location.point - receiver).coordinates();
		const auto wi = linalg::try_normalize(ray);
		if (!n || !wi)
			return std::unexpected(NumericError::degenerate);
		const double cosine = -linalg::dot(*n, *wi);
		auto density = probability::area_to_solid_angle(
			probability::AreaHit<>{draw->weight, linalg::length(ray), cosine}, directions);
		if (!density.valid())
			return std::unexpected(NumericError::singular);
		return LightSample{geometry::Direction<double>{*wi}, cosine > 0 ? *le : 0., density};
	}
} // namespace almond::math::examples
