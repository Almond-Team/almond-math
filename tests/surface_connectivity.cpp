#include "almond/math/topology/complex.hpp"
#include "cases/surfaces.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool surface_connectivity()
	{
		using namespace topology;
		std::array tets{Tet{0, 1, 2, 3}, Tet{0, 2, 1, 4}};
		auto c = Complex::make<4>(5, tets).value();
		auto shared = c.find(Face{2, 1, 0}).value();
		auto co = c.cell(2, shared.id).cofaces;
		if (c.count(1) != 9 || c.count(2) != 7 || c.count(3) != 2 || co.size() != 2 || co[0].sign == co[1].sign ||
		    shared.sign != -1 || c.link(2, shared.id, 0).size() != 2)
			return false;
		auto build = [](Id n, std::initializer_list<Face> f)
		{
			return Complex::surface(n, {f.begin(), f.size()});
		};
		if (build(3, {{0, 1, 1}}).error().issue != Issue::repeat ||
		    build(3, {{0, 1, 3}}).error().issue != Issue::index ||
		    build(3, {{0, 1, 2}, {2, 1, 0}}).error().issue != Issue::duplicate)
			return false;
		auto two = build(6, {{0, 1, 2}, {3, 4, 5}}).value();
		if (two.count(1) != 6 || inspect(two).components != 2 || inspect(two).loops.size() != 2)
			return false;
		auto has = [](auto mesh, Issue issue)
		{
			auto r = inspect(*mesh);
			return !orient(*mesh) && std::ranges::any_of(r.defects,
			                                             [&](auto d)
			                                             {
															 return d.issue == issue;
														 });
		};
		if (!has(build(4, {{0, 1, 2}}), Issue::isolated) || !has(build(5, {{0, 1, 2}, {0, 3, 4}}), Issue::split_fan) ||
		    !has(build(5, {{0, 1, 2}, {1, 0, 3}, {0, 1, 4}}), Issue::branch) ||
		    !has(build(6, {{0, 2, 3}, {0, 3, 1}, {2, 4, 5}, {2, 5, 3}, {4, 1, 0}, {4, 0, 5}}), Issue::nonorientable))
			return false;
		auto bad = build(4, {{0, 1, 2}, {0, 3, 2}}).value();
		auto fixed = orient(bad).value();
		auto r = inspect(fixed.mesh);
		auto line = Complex::make<2>(2, std::array<Edge, 1>{Edge{1, 0}}).value();
		auto points = Complex::make<1>(2, {}).value();
		return r.valid() && r.loops.size() == 1 && fixed.corner_order[1] == Face{0, 2, 1} &&
		       fixed.mesh.face(1) == Face{0, 2, 3} && line.count(1) == 1 && points.count(0) == 2;
	}
} // namespace almond::math::tests
