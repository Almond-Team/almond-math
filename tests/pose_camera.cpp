#include "../examples/pose_fit.hpp"
#include "almond/math/geometry/pose_camera.hpp"
#include "almond/math/geometry/registration.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace geometry;
		using lie::Side;
		struct World;
		struct Camera;
		constexpr ClipConvention clip{Handedness::left, DepthRange::zero_to_one, DepthOrder::forward};
		template <typename T>
		struct Fixture
		{
			using G = lie::SE<3, T, World, Camera>;
			static auto pose()
			{
				typename G::Matrix m;
				m(0, 1) = -1;
				m(1, 0) = 1;
				m(2, 2) = 1;
				m(3, 3) = 1;
				m(0, 3) = 1;
				m(1, 3) = -2;
				m(2, 3) = 1;
				return *G::from_matrix(m);
			}
			template <Side S, typename Group>
			static auto sample(const Group& g, ActiveBlocks active = {}, T z = T{3})
			{
				CameraIntrinsics<T> camera{2, 4, 1, 2, 4, 4, ScreenY::down, PixelCenters::half_integer};
				Viewport<T> viewport{10, 20, 4, 4, ScreenY::down};
				Point<T, World> p{linalg::make_vec<T, World>(T{1}, T{-1}, z)};
				Element<PixelSpace<clip, Camera>, T> target;
				target[0] = 10;
				target[1] = 24;
				return observe_pose<clip, S>(g, p, camera, T{1}, T{9}, viewport, target, active);
			}
			template <Side S>
			static auto differences(const G& g) -> bool
			{
				auto obs = sample<S>(g);
				using X = lie::Tangent<lie::Motion<3>, T, lie::UpdateFrame<S, World, Camera>>;
				T h = std::cbrt(std::numeric_limits<T>::epsilon());
				for (size_t j = 0; j < 6; ++j)
				{
					auto basis = *X::basis(j);
					auto p = sample<S>(*lie::plus<S>(g, basis * h)), m = sample<S>(*lie::plus<S>(g, basis * (-h)));
					if (!p || !m || !obs)
						return false;
					auto exact = *obs->apply(basis);
					for (size_t i = 0; i < 2; ++i)
						if (std::abs((p->residual[i] - m->residual[i]) / (2 * h) - exact[i]) > 32 * h * h)
							return false;
				}
				return true;
			}
		};
		template <typename T>
		auto pose_derivatives() -> bool
		{
			using F = Fixture<T>;
			auto g = F::pose();
			auto l = F::template sample<Side::left>(g);
			auto r = F::template sample<Side::right>(g);
			if (!l || !r || !l->pose || !r->pose || l->loss != T{2.5})
				return false;
			auto right = linalg::compose(*l->pose, *lie::adjoint_matrix(g));
			if (linalg::frobenius_norm(right - *r->pose) != 0)
				return false;
			auto pull = l->pullback(linalg::euclidean_covector(l->residual));
			constexpr std::array<T, 12> rows{0.25, 2.5, 0.5, 0.5, 0, -0.25, 4.25, 0.5, -2, 0, -1, -0.25};
			constexpr std::array<T, 6> vjp{-3.75, 4.5, 3, 1, 1, -0.25};
			for (size_t j = 0; j < 6; ++j)
				if (!pull || (*pull)[j] != vjp[j] || (*l->pose)(0, j) != rows[j] || (*l->pose)(1, j) != rows[j + 6])
					return false;
			for (int mask = 0; mask < 8; ++mask)
			{
				ActiveBlocks a{bool(mask & 1), bool(mask & 2), bool(mask & 4)};
				auto s = F::template sample<Side::right>(g, a);
				if (!s || s->pose.has_value() != a.pose || s->point.has_value() != a.point ||
				    s->calibration.has_value() != a.calibration)
					return false;
			}
			auto zero = F::template sample<Side::left>(g, {}, T{-1});
			return !zero && F::template differences<Side::left>(g) && F::template differences<Side::right>(g);
		}
		template <typename T>
		auto registration() -> bool
		{
			using P = Point<T, World>;
			using Q = Point<T, Camera>;
			std::array<P, 4> a{};
			for (size_t i = 0; i < 3; ++i)
			{
				linalg::Vec3<T, World> e;
				e[i] = 1;
				a[i + 1] = P{e};
			}
			std::array<Q, 4> b{};
			auto rigid = Fixture<T>::pose();
			auto m = rigid.matrix();
			for (size_t i = 0; i < 3; ++i)
				for (size_t j = 0; j < 3; ++j)
					m(i, j) *= 2;
			auto g = *lie::Sim<3, T, World, Camera>::from_matrix(m);
			auto obs = Fixture<T>::template sample<Side::left>(g);
			if (!obs || (*obs->pose)(0, 6) != 0 || (*obs->pose)(1, 6) != 0)
				return false;
			auto tol = T{512} * std::numeric_limits<T>::epsilon();
			for (bool scaled : {true, false})
			{
				for (size_t i = 0; i < 4; ++i)
					b[i] = scaled ? g.apply(a[i]) : rigid.apply(a[i]);
				auto sim =
					register_points<lie::Similarity<3>>(std::span{std::as_const(a)}, std::span{std::as_const(b)});
				auto fit = register_points<lie::Motion<3>>(std::span{std::as_const(a)}, std::span{std::as_const(b)});
				if (!sim || !fit || sim->rank != 3 || sim->rms > tol ||
				    std::abs(lie::scale_factor(sim->pose) - (scaled ? 2 : 1)) > tol ||
				    (scaled ? fit->rms < T{0.1} : fit->rms > tol))
					return false;
				auto [err, jac] = point_residual<Side::left>(sim->pose, a[2], b[2]);
				if (linalg::length(err.coordinates()) > tol || std::abs(jac(2, 6) - 1) > tol)
					return false;
			}
			a[2] = a[3] = a[1];
			return !register_points<lie::Motion<3>>(std::span{std::as_const(a)}, std::span{std::as_const(b)});
		}
	} // namespace
	auto pose_camera() -> bool
	{
		return examples::pose_fit::check() && registration<float>() && registration<double>() &&
		       pose_derivatives<float>() && pose_derivatives<double>();
	}
} // namespace almond::math::tests
