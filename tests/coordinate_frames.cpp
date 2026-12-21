#include "almond/math/coordinates/atlas.hpp"
#include "almond/math/coordinates/frame.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace coordinates;
		template <class T>
		bool regular()
		{
			auto c = polar<T>();
			using F = CoordinateFrame<decltype(c)>;
			auto p = *decltype(c)::Arguments::make({2}, {0});
			auto f = prepare_frame(c, p);
			if (!f || !f->lame() || f->lame()->at(1) != 2)
				return false;
			typename F::Physical unit;
			unit[1] = 1;
			auto v = f->contravariant(unit);
			if (!v || (*v)[1] != T{0.5} || f->metric.lower(*v)[1] != 2 || f->metric.contract(*v, *v) != 1 ||
			    (*f->physical(*v))[1] != 1)
				return false;
			auto cyl = cylindrical<T>();
			auto cf = prepare_frame(cyl, *decltype(cyl)::Arguments::make({2}, {0}, {5}));
			auto s = spherical<T>();
			T h = std::numbers::pi_v<T> / 2;
			auto sp = *decltype(s)::Arguments::make({2}, {h}, {0});
			auto sf = prepare_frame(s, sp);
			auto patch = restrict_axes<1, 2>(s, sp);
			auto r = prepare_frame(patch, *decltype(patch)::Arguments::make({h}, {0}));
			return cf && cf->lame()->at(2) == 1 && sf && sf->lame()->at(2) == 2 && r &&
			       std::abs(r->density - 4) < 1e-5 && !prepare_frame(s, *decltype(s)::Arguments::make({2}, {0}, {0})) &&
			       !prepare_frame(c, *decltype(c)::Arguments::make({0}, {0}));
		}
	} // namespace
	bool coordinate_frames()
	{
		using D = Cartesian<2>;
		auto f = chart<D, 3>(
			[](const auto& y)
			{
				return linalg::make_vec(y[0] + y[1], y[1], y[0] - y[0]);
			});
		auto r = prepare_frame(f, *Coordinates<D>::make({2}, {3}));
		if (!r || r->rank.count != 2 || r->lame() || std::abs(r->density - 1) > 1e-12)
			return false;
		auto p = r->tangent_projector();
		auto n = r->normal_projector();
		return regular<float>() && regular<double>() && linalg::frobenius_norm(linalg::compose(p, p) - p) < 1e-12 &&
		       n(2, 2) == 1 &&
		       linalg::frobenius_norm(linalg::compose(r->reciprocal, r->jacobian) -
		                              linalg::identity<D::Space, double>()) < 1e-12;
	}
} // namespace almond::math::tests
