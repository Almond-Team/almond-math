#include "almond/math/geometry/blending.hpp"
#include "almond/math/gpu.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	void transforms_cases(Suite& s)
	{
		using namespace almond::math;
		using namespace geometry;
		using namespace linalg;
		Affine<> identity{};
		for (unsigned i = 0; i < 3; ++i)
			identity.linear(i, i) = 1;
		auto first = identity;
		first.translation = Displacement<>{make_vec(5.f, 6.f, 7.f)};
		for (unsigned i = 0; i < 3; ++i)
			first.linear(i, i) = 2.f + static_cast<float>(i);
		auto second = identity;
		second.linear(0, 1) = 1;
		second.translation = Displacement<>{make_vec(-1.f, 2.f, 3.f)};
		const std::array maps{first, second};
		const std::array records{gpu::affine_rows(first), gpu::affine_rows(second)};
		const auto data = std::bit_cast<std::array<unsigned, 24>>(records);
		std::array palette{identity, identity, identity, identity};
		palette[1].translation = Displacement<>{make_vec(4.f, 0.f, 0.f)};
		auto skin = lbs4(palette, {1, 3, 0, 0});
		require(skin && !lbs4(palette, {}) && !lbs4(palette, {-1, 1, 1, 1}) &&
		        !lbs4(palette, {1, 1, 1, std::numeric_limits<float>::infinity()}));
		palette[1] = identity;
		palette[1].linear(0, 0) = palette[1].linear(1, 1) = -1;
		auto flat = lbs4(palette, {1, 1, 0, 0});
		require(flat && !normal_matrix(*flat));
		for (auto kind : {"source", "ir"})
		{
			auto out = s.run({s.root / "precise-column" / kind / "transforms.spv"}, data, 80, 2);
			for (unsigned i = 0; i < 2; ++i)
			{
				auto w = [&](unsigned j)
				{
					return out.at(i * 40 + j);
				};
				auto check = [&](unsigned j, double cpu, double ref)
				{
					s.check({"transforms", "affine-rows"}, i * 40 + j, cpu, std::bit_cast<float>(w(j)), ref);
				};
				const auto one = make_vec(1.f, 1.f, 1.f);
				const auto axis = make_vec(1.f, 0.f, 0.f);
				auto& m = maps[i];
				auto p = transform_point(m, Point<>{one});
				auto d = transform_direction(m, geometry::Direction<>{one});
				auto n = transform_normal(m, Normal<>{one});
				require(n && !w(6));
				constexpr std::array<double, 18> refs{7, 9, 11, 2, 3, 4, .5, 1. / 3, .25, 1, 3, 4, 2, 1, 1, 1, 0, 1};
				for (unsigned k = 0; k < 3; ++k)
				{
					check(k, p.coordinates()[k], refs[i * 9 + k]);
					check(k + 3, d.coordinates()[k], refs[i * 9 + 3 + k]);
					check(k + 7, n->coordinates()[k], refs[i * 9 + 6 + k]);
					check(k + 10, k == 1 ? 2 : 0, k == 1 ? 2 : 0);
					check(k + 13, k == 1 ? 1 : 0, k == 1 ? 1 : 0);
				}
				require(w(16) == 0 && w(17) == (i ? 6u : 0u) && try_decompose_trs(m).has_value() == (i == 0));
				TRS<> a{{UnitQuat<>::identity(), {}}, one};
				auto end = *UnitQuat<>::from_quat({0, 0, 0, i ? -1.f : 1.f});
				TRS<> b{{end, Displacement<>{make_vec(4.f, 0.f, 0.f)}}, make_vec(3.f, 1.f, 1.f)};
				for (unsigned k = 0; k < 3; ++k)
				{
					const auto mixed = interpolate(a, b, .5f * static_cast<float>(k), RotationBlend::spherical);
					const auto image = transform_point(*mixed, Point<>{axis}).coordinates();
					check(18 + 3 * k, image[0], k == 1 ? 2 : 1);
					check(19 + 3 * k, image[1], k == 1 ? 2 : 0);
					check(20 + 3 * k, image[2], 0);
				}
				check(27, transform_point(*skin, Point<>{axis}).coordinates()[0], 4);
				check(28, transform_direction(*skin, geometry::Direction<>{axis}).coordinates()[0], 1);
				require(w(29) == 9 && w(30) == 2 && w(31) == 1 && w(32) == 5);
				check(33, transform_point(*flat, Point<>{axis}).coordinates()[0], 0);
				check(34, 2, 2);
				check(35, dot(n->coordinates(), d.coordinates()), 3);
			}
		}
	}
} // namespace gpu_tests
