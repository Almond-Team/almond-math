#include <Eigen/Geometry>
#include <cstdio>
#include <igl/dqs.h>

#include "almond/math/geometry/skinning.hpp"
auto main() -> int
{
	using namespace almond::math;
	using namespace geometry;
	using Bone = SkinBone<double, void>;
	std::vector<Eigen::Quaterniond> q;
	std::vector<Eigen::Vector3d> t;
	auto make = [&](double angle)
	{
		q.emplace_back(Eigen::AngleAxisd{angle, Eigen::Vector3d::UnitZ()});
		t.emplace_back(angle, angle * angle, 1.);
		auto r = linalg::UnitQuat<double>::from_quat(linalg::Quat<double>{q.back().w(), 0, 0, q.back().z()});
		return *Bone::make(Rigid<double>{*r, Displacement<double>{linalg::make_vec(angle, angle * angle, 1.)}});
	};
	std::array bones{make(-1.), make(1.), make(-0.2), make(0.5)};
	Eigen::MatrixXd v(33, 3), w(33, 4), out;
	for (int k = 0; k < 33; ++k)
	{
		double h = k / 32.;
		v.row(k) << std::cos(k), std::sin(k), h;
		w.row(k) << 0.75 * h, 0.75 * (1. - h), 0.125, 0.125;
	}
	igl::dqs(v, w, q, t, out);
	double error = 0;
	for (int k = 0; k < 33; ++k)
	{
		auto pose = dqs4(bones, {w(k, 0), w(k, 1), w(k, 2), w(k, 3)});
		if (!pose)
			return 1;
		auto p = transform_point(*pose, Point<double>{linalg::make_vec(v(k, 0), v(k, 1), v(k, 2))});
		for (int j = 0; j < 3; ++j)
			error = std::max(error, std::abs(p.coordinates()[j] - out(k, j)));
	}
	std::printf("libigl DQS max error %g\n", error);
	return error > 1e-12;
}
