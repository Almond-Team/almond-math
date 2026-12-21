#pragma once
#include "almond/math/discrete/spin_transform.hpp"
namespace almond::math::discrete
{
	struct EdgeIntegral
	{
		Vec value;
		double minimum, parameter;
	};
	EdgeIntegral integrate_edge(Vec edge, Quaternion a, Quaternion b);
	struct Differential
	{
		std::vector<Vec> edges;
		std::vector<Id> singular_vertices, singular_edges, singular_faces;
		bool regular() const
		{
			return singular_vertices.empty() && singular_edges.empty() && singular_faces.empty();
		}
	};
	SpinResult<Differential> integrate_field(const Complex&, Positions, std::span<const Quaternion>,
	                                         double tolerance = 1e-12);
	struct Distortion
	{
		struct Face
		{
			double largest, smallest, ratio;
		};
		std::vector<Face> faces;
		std::vector<Id> collapsed;
		double mean_error{};
	};
	SpinResult<Distortion> distortion(const Complex&, const Metric&, Positions);
} // namespace almond::math::discrete
