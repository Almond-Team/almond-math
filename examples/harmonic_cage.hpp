#pragma once
#include "almond/math/discrete/cage.hpp"
namespace almond::math::examples
{
	struct HarmonicSquare
	{
		using V = discrete::Vec;
		std::vector<V> vertices;
		std::vector<topology::Face> faces;
		std::vector<discrete::Binding> bindings;
		HarmonicSquare()
		{
			vertices = {V{}, linalg::make_vec(1., 0., 0.), linalg::make_vec(1., 1., 0.), linalg::make_vec(0., 1., 0.)};
			for (std::size_t i = 0; i < 4; ++i)
			{
				auto j = (i + 1) % 4;
				bindings.push_back({i, {i}});
				bindings.push_back({4 + i, {i, j}});
				vertices.push_back((vertices[i] + vertices[j]) * .5);
				faces.push_back({i, 4 + i, 8});
				faces.push_back({4 + i, j, 8});
			}
			vertices.push_back(linalg::make_vec(.5, .5, 0.));
		}
		auto prepare() const
		{
			auto mesh = topology::Complex::surface(vertices.size(), faces).value();
			return discrete::Cage::prepare(2, mesh, vertices, discrete::Positions{vertices}.first(4), bindings);
		}
	};
} // namespace almond::math::examples
