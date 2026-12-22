#include "almond/math/gs/conditional.hpp"
#include "almond/math/gs/motion.hpp"
#include "almond/math/gs/refinement.hpp"
#ifdef ALMOND_GS_COMPARE_SOPHUS
#include <sophus/se3.hpp>
#endif

namespace
{
	using namespace almond::math;
	using namespace almond::math::gs;
	using V = linalg::Vec3<double>;
	using P = geometry::Point<double>;
	using D = geometry::Displacement<double>;
	auto v(double x, double y = 0, double z = 0)
	{
		return linalg::make_vec(x, y, z);
	}
	bool close(double x, double y)
	{
		return std::abs(x - y) < 1e-10;
	}
	bool trajectories()
	{
		Splat<double> s{31};
		std::array<V, 4> cubic{v(0), v(0), v(0), v(1)};
		Trajectory<double> curve{0, 1, cubic};
		auto sample = sample_at(s, 1., curve);
		if (!sample || sample->splat.id != 31 || sample->splat.geometry.center.coordinates()[0] != 1 ||
		    sample->velocity->coordinates()[0] != 3)
			return false;
		// Hermite endpoints (0,0) and (8,12), converted to Bezier controls over two seconds.
		std::array<V, 4> control{v(0), v(0), v(8) - scale(v(12), 2. / 3.), v(8)};
		constexpr std::array knots{0., 0., 0., 0., 2., 2., 2., 2.};
		auto spline = interpolation::BSpline<double, 3>::make(3, knots, control);
		if (!spline)
			return false;
		auto x = sample_at(s, 1., Trajectory<double>{0, 1, {}, &*spline});
		auto hull = Trajectory<double>{0, 1, {}, &*spline}.bounds(0, 2);
		if (!hull || (*hull)[0][0] != 0 || (*hull)[1][0] != 8)
			return false;
		if (!x || !close(x->velocity->coordinates()[0], 3) || !close(x->splat.geometry.center.coordinates()[0], 1))
			return false;
		auto range = curve.bounds(-2, 1);
		for (int i = -20; i <= 10; i++)
		{
			auto offset = curve(i * .1)->offset[0];
			if (!range || offset < (*range)[0][0] || offset > (*range)[1][0])
				return false;
		}
		curve.seconds_per_unit = 2;
		return close(curve(2)->velocity[0], 1.5) && sample_at(s, 1.)->visibility == 1;
	}
	bool rigid()
	{
#ifdef ALMOND_GS_COMPARE_SOPHUS
		for (double t : {-2., 0., 1e-10, .125, 1.})
		{
			TwistMotion<double> a;
			a.base.angular = v(.3, .2, -.1);
			a.base.linear = v(-1, .5, .75);
			Sophus::SE3d::Tangent xi;
			xi << -1, .5, .75, .3, .2, -.1;
			auto ref = Sophus::SE3d::exp(t * xi).matrix().eval();
			auto q = pose_at(a, t);
			if (!q)
				return false;
			for (int i = 0; i < 3; i++)
			{
				if (!close(q->map.translation.coordinates()[i], ref(i, 3)))
					return false;
				for (int j = 0; j < 3; j++)
					if (!close(q->map.linear(i, j), ref(i, j)))
						return false;
			}
		}
#endif
		Splat<double> s{31};
		s.geometry.center = P{v(2)};
		TwistMotion<double> motion;
		motion.pivot = P{v(1)};
		motion.base.angular = v(0, 0, std::numbers::pi / 2);
		auto sample = sample_at(s, 1., motion);
		if (!sample || linalg::length(sample->splat.geometry.center.coordinates() - v(1, 1)) > 1e-12)
			return false;
		Surfel<double> disk{s.geometry.center, D{v(1)}, D{v(0, 1)}};
		auto moved = sample_at(disk, 1., motion);
		if (!moved || !close(moved->a.coordinates()[1], 1.) || !close(moved->b.coordinates()[0], -1.))
			return false;
		auto map = geometry::Affine<double, void>{scale(s.geometry.factor, 2.), D{v(3)}};
		auto carried = transport_motion(motion, map);
		auto q = s;
		q.geometry.center = geometry::transform_point(map, q.geometry.center);
		q.geometry.factor = map.linear;
		if (!carried ||
		    linalg::length(sample_at(q, 1., *carried)->splat.geometry.center.coordinates() - v(5, 2)) > 1e-10)
			return false;
		map.linear(0, 1) = 1;
		if (transport_motion(motion, map))
			return false;
		motion.profile = TwistModel::trigs;
		motion.base.angular = {};
		motion.base.linear = v(1);
		motion.log_duration = std::log(2.);
		auto shifted = sample_at(s, 2., motion);
		Gaussian4D<double>::Blocks b{};
		b.xx = linalg::identity<Gaussian4D<double>::X, double>();
		b.mean_x = s.geometry.center.coordinates();
		b.xx(0, 0) = 5;
		b.xu(0, 0) = b.uu(0, 0) = 4;
		auto joint = Gaussian4D<double>::from_blocks(b)->evaluate(2.);
		auto sampled = sample_at(*Gaussian4D<double>::from_blocks(b, .5), 2.);
		if (!sampled || !close(sampled->bake().alpha, .5 * std::exp(-.5)))
			return false;
		if (!joint || !shifted || !close(joint->alpha, shifted->visibility) ||
		    linalg::length(joint->mean - shifted->splat.geometry.center.coordinates()) > 1e-12)
			return false;
		motion.residual[1].linear = v(2);
		if (!close(sample_at(s, 2., motion)->splat.geometry.center.coordinates()[0], 5.5))
			return false;
		motion.residual = {};
		if (!shifted || !close(shifted->visibility, std::exp(-.5)) ||
		    !close(shifted->splat.geometry.center.coordinates()[0], 4))
			return false;
		motion.base.angular = v(0, 0, 1e-12);
		if (!close(sample_at(s, 2., motion)->splat.geometry.center.coordinates()[0], 4))
			return false;
		motion.profile = TwistModel::axial_quartic;
		motion.base.angular = v(0, 0, 1);
		motion.quartic.fill(2);
		if (!close(sample_at(s, 1., motion)->splat.geometry.center.coordinates()[2], 2))
			return false;
		motion.profile = TwistModel::static_pose;
		return sample_at(s, 100., motion)->visibility == 1;
	}
	bool lifetime()
	{
		Visibility<double> window{Lifetime::gaussian, 3, 2};
		Visibility<double> ms{Lifetime::gaussian, 2000, 2000, 0, nullptr, {1, 1000}};
		auto limits = ms.active_bounds(std::exp(-.5));
		if (!limits || limits->first != 1 || limits->last != 5 || *ms(4) != *window(4))
			return false;
		auto bound = window.active_bounds(std::exp(-.5));
		auto tail = window(79.);
		if (!tail || *tail <= 0 || *tail >= std::numeric_limits<double>::min())
			return false;
		if (!bound || bound->first != 1 || bound->last != 5 || bound->contains(1))
			return false;
		window = {Lifetime::interval, 1, 5};
		if (*window(1) != 1 || *window(5) != 0)
			return false;
		window = {Lifetime::smooth, 1, 5, 1};
		if (!close(*window(1.5), .5) || *window(4) != 1)
			return false;
		using S = interpolation::BSpline<double, 1>;
		auto spline = S::make(1, std::array{0., 0., 1., 1.}, std::array{linalg::make_vec(0.), linalg::make_vec(1.)});
		if (!spline)
			return false;
		window = {Lifetime::spline, 0, 1, 0, &*spline};
		return close(*window(.75), .75) && *window(-1) == 0;
	}
	bool refinement()
	{
		using B = probability::GaussianBlocks<VectorSpace<3>, VectorSpace<4>, double>;
		B b{};
		b.xx = linalg::identity<VectorSpace<3>, double>();
		b.uu = linalg::identity<VectorSpace<4>, double>();
		Refinement<B::Joint, double> r;
		auto before = refine(b, r);
		auto bands = temporal_encoding(.5);
		if (!before || before->xx(0, 0) != 1 || !close((*bands)[0], 1) || !close((*bands)[3], -1))
			return false;
		r.lower_delta[0] = std::log(2.);
		auto updated = refine(b, r);
		if (!updated || !close(updated->xx(0, 0), 4))
			return false;
		r.lower_delta[3] = NAN;
		return !refine(b, r) && b.xx(0, 0) == 1;
	}
} // namespace
bool gs_motion_tests()
{
	return trajectories() && rigid() && lifetime() && refinement();
}
