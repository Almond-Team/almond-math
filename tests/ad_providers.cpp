#include <gtest/gtest.h>

#include "almond/math/calculus.hpp"
#include "almond/math/calculus/reverse.hpp"
#include "cases/forward_provider.hpp"
#include "cases/providers.hpp"

TEST(DifferentiationProviders, DerivativeOfSquare)
{
	using namespace almond::math::tests::providers;
	EXPECT_DOUBLE_EQ(forward<autodiff::dual>(3), 6);
	EXPECT_DOUBLE_EQ(forward<autodiff::real>(3), 6);
	EXPECT_DOUBLE_EQ(reverse(3), 6);
	EXPECT_DOUBLE_EQ(jet(3), 6);
}

namespace
{
	template <typename T>
	auto smooth_function(T x) -> T
	{
		using std::exp;
		using std::sin;
		return sin(x) * exp(x);
	}
	template <typename T>
	auto external_forward(double v) -> double
	{
		T x = v;
		return autodiff::derivative(smooth_function<T>, autodiff::wrt(x), autodiff::at(x));
	}
} // namespace
TEST(DifferentiationProviders, SmoothFunction)
{
	using namespace almond::math::calculus;
	for (double x : {-0.8, 0.0, 0.3, 1.0, 2.0})
	{
		const auto expected = (std::sin(x) + std::cos(x)) * std::exp(x);
		const auto result = jvp(smooth_function<Jet<double>>, at(x), along(1.));
		const auto fd_result = difference(smooth_function<double>, x, step_size(x));
		ASSERT_TRUE(fd_result);
		EXPECT_NEAR(result.derivative, expected, 1.e-12);
		EXPECT_NEAR(*fd_result, expected, 1.e-8);
		EXPECT_NEAR(external_forward<autodiff::dual>(x), expected, 1.e-12);
		EXPECT_NEAR(external_forward<autodiff::real>(x), expected, 1.e-12);
		EXPECT_NEAR(smooth_function(ceres::Jet<double, 1>{x, 0}).v[0], expected, 1.e-12);
	}
}
TEST(DifferentiationProviders, SharedExpression)
{
	using namespace almond::math;
	calculus::reverse::Tape<double> t;
	auto x = t.input(), y = t.input(), s = x * y;
	auto p = t.freeze({s + s, s * s});
	for (double v : {0., 1., 2., 3.})
	{
		auto expected = tests::providers::shared(v, 3);
		auto actual = p.linearize(std::array{v, 3.})->pullback(std::array{1., -1.}).value();
		EXPECT_DOUBLE_EQ(expected[0], (2 - 6 * v) * 3);
		EXPECT_DOUBLE_EQ(expected[1], (2 - 6 * v) * v);
		EXPECT_DOUBLE_EQ(expected[0], actual.components[0]);
		EXPECT_DOUBLE_EQ(expected[1], actual.components[1]);
	}
}
TEST(DifferentiationProviders, HigherOrders)
{
	using namespace almond::math::calculus;
	using A = autodiff::dual4th;
	A x = 2., y = -1.;
	auto f = [](A a, A b) -> A
	{
		A s = a * b;
		return s * s + s;
	};
	auto ref = autodiff::derivatives(f, autodiff::wrt(x, y, x, y), autodiff::at(x, y));
	auto g = [](auto a, auto b)
	{
		auto s = a * b;
		return s * s + s;
	};
	auto p = at(2., -1.);
	EXPECT_DOUBLE_EQ(ref[2], (partial<0, 1>(g, p)));
	EXPECT_DOUBLE_EQ(ref[3], (partial<0, 1, 0>(g, p)));
	EXPECT_DOUBLE_EQ(ref[4], (partial<0, 1, 0, 1>(g, p)));
	using R = autodiff::real4th;
	R a = 2., b = -1.;
	auto directional = [](R x, R y) -> R
	{
		R s = x * y;
		return s * s + s;
	};
	auto d = autodiff::derivatives(directional, autodiff::along(3., 2.), autodiff::at(a, b));
	auto series = taylor<4>(g, p, along(3., 2.));
	for (std::size_t n = 0; n < 5; ++n)
		EXPECT_DOUBLE_EQ(d[n], series.derivative(n).value());
}

TEST(DifferentiationProviders, SharedCameraLoss)
{
	namespace loss = almond::math::examples::camera_loss;
	auto x = loss::inputs();
	auto g = almond::math::tests::providers::camera_gradient(x);
	auto reference = loss::analytical(x);
	auto plan = loss::prepare();
	EXPECT_LT(loss::error(g, reference), 1.e-10);
	EXPECT_LT(loss::error(g, loss::reverse(plan, x)), 1.e-10);
	EXPECT_LT(loss::error(g, loss::forward<4>(x)), 1.e-10);
}
TEST(DifferentiationProviders, RepeatedCameraLoss)
{
	namespace loss = almond::math::examples::camera_loss;
	namespace reference = almond::math::tests::providers;
	auto baseline = loss::inputs();
	auto replay = reference::record_camera(baseline);
	for (std::size_t n : {0, 3, 26, 256, 257, 0})
	{
		auto x = baseline;
		loss::update(x, n, .125);
		auto result = loss::analytical(x);
		EXPECT_LT(loss::error(result, replay(x)), 1.e-10);
		EXPECT_LT(loss::error(result, reference::camera_forward<autodiff::dual>(x)), 1.e-10);
		EXPECT_LT(loss::error(result, reference::camera_forward<autodiff::real>(x)), 1.e-10);
	}
}
