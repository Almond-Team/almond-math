#pragma once
#include "almond/math/geometry/pose_camera.hpp"
#include "almond/math/geometry/registration.hpp"
namespace almond::math::examples::pose_fit
{
	using namespace geometry;
	using P = Point<double, frame::World>;
	using Q = Point<double, frame::View>;
	inline auto fit()
	{
		std::array<P, 4> a{};
		std::array<Q, 4> b{};
		for (std::size_t i = 0; i < 4; ++i)
		{
			linalg::Vec3<double, frame::World> x;
			if (i)
				x[i - 1] = 1;
			a[i] = P{x};
			b[i] = Q{linalg::make_vec<double, frame::View>(1. - x[1], x[0] - 2., 1. + x[2])};
		}
		return register_points<lie::Motion<3>>(std::span{std::as_const(a)}, std::span{std::as_const(b)});
	}
	inline auto evaluate(const lie::SE<3, double, frame::World, frame::View>& pose)
	{
		constexpr ClipConvention c{Handedness::left, DepthRange::zero_to_one, DepthOrder::forward};
		auto p = P{linalg::make_vec<double, frame::World>(1., -1., 3.)};
		auto target = linalg::make_vec<double, ScreenFrame<c, frame::View>>(10., 24.);
		return observe_pose<c, lie::Side::left>(pose, p, {2, 4, 1, 2, 4, 4, ScreenY::down, PixelCenters::half_integer},
		                                        1., 9., {10, 20, 4, 4, ScreenY::down}, target, {true, false, false});
	}
	inline auto check() -> bool
	{
		auto result = fit();
		if (!result || result->rms > 1.e-12)
			return false;
		auto observation = evaluate(result->pose);
		if (!observation)
			return false;
		auto w = observation->pullback(linalg::euclidean_covector(observation->residual));
		return w && std::abs((*w)[0] + 3.75) < 1.e-12;
	}
} // namespace almond::math::examples::pose_fit
