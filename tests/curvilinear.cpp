#include "almond/math/calculus/chart_nabla.hpp"
#include "almond/math/coordinates/atlas.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace coordinates;
		using namespace calculus;
		auto near(double a, double b)
		{
			return std::abs(a - b) < 2e-5;
		}
		template <Method M>
		bool polar_case()
		{
			auto c = polar<>();
			auto op = on_chart<M>(c, 0.001);
			auto p = *decltype(c)::Arguments::make({2}, {1});
			auto radial = [](const auto& x)
			{
				return local::direction<typename std::remove_cvref_t<decltype(x)>::coefficient_type, Polar<>::Space>(0);
			};
			auto f = [](const auto& x)
			{
				return x[0] * x[0];
			};
			auto g = op.gradient(f, p);
			auto metric = []<class V, class T>(const Element<V, T>& x)
			{
				linalg::LinearMap<V, V, T> m;
				m(0, 0) = coefficient_traits<T>::one();
				m(1, 1) = x[0] * x[0];
				return m;
			};
			auto explicit_metric = with_metric_field<M>(c, metric, 0.001);
			return g && near((*g)[0], 4) && near(op.divergence(radial, p).value(), 0.5) &&
			       near(nabla_squared(op)(f)(p).value(), 4) && near(explicit_metric.laplacian(f, p).value(), 4) &&
			       !op.gradient(f, *decltype(c)::Arguments::make({0}, {1}));
		}
		template <Method M>
		bool cylinder()
		{
			auto c = cylindrical<>();
			auto op = on_chart<M>(c, 0.001);
			auto p = *decltype(c)::Arguments::make({2}, {1}, {-1});
			auto rotation = []<class V, class B>(const Element<V, B>&)
			{
				return local::direction<B, V>(1);
			};
			auto f = [](const auto& x)
			{
				return x[0] * x[1] * x[2];
			};
			auto w = op.evaluate(op.vorticity(rotation), p).value();
			auto curl = op.curl(rotation, p).value();
			auto exact = op.template d<1>(op.df(f), p).value();
			auto cg = op.curl(op.gradient(f), p).value();
			return near(w[0], 4) && near(curl[2], 2) && near(exact[0], 0) && near(exact[1], 0) && near(exact[2], 0) &&
			       near(cg[0], 0) && near(cg[1], 0) && near(cg[2], 0) &&
			       near(op.divergence(op.curl(rotation), p).value(), 0);
		}
		template <Method M>
		bool sphere_height()
		{
			auto c = spherical<>();
			auto base = *decltype(c)::Arguments::make({2}, {1}, {1});
			auto check = [](auto patch)
			{
				auto op = on_chart<M>(patch, 0.001);
				auto p = *decltype(patch)::Arguments::make({1}, {1});
				auto z = [&](const auto& y)
				{
					return patch.formula(y)[2];
				};
				auto delta = op.laplacian(z, p);
				return delta && near(*delta, -std::cos(1.));
			};
			return check(restrict_axes<1, 2>(c, base)) && check(restrict_axes<2, 1>(c, base));
		}
	} // namespace
	bool curvilinear()
	{
		return sphere_height<Method::forward_ad>() && sphere_height<Method::central_difference>() &&
		       polar_case<Method::forward_ad>() && polar_case<Method::central_difference>() &&
		       cylinder<Method::forward_ad>() && cylinder<Method::central_difference>();
	}
} // namespace almond::math::tests
