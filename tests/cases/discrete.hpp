#pragma once
#include "almond/math/discrete/cochain.hpp"
#include "surfaces.hpp"
namespace almond::math::tests::cases
{
	struct Mesh
	{
		topology::Complex c;
		std::vector<discrete::Vec> x;
		explicit Mesh(const Surface& s) : c(topology::Complex::surface(s.points.size(), s.faces).value())
		{
			for (auto [a, b, z] : s.points)
				x.push_back(linalg::make_vec(a, b, z));
		}
	};
} // namespace almond::math::tests::cases
