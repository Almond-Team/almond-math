#include <benchmark/benchmark.h>

#include "almond/math/ga/conversions.hpp"
#include "almond/math/graphics.hpp"

namespace
{
	namespace math = almond::math;
	namespace la = math::linalg;
	namespace g = math::geometry;

	void camera_ray(benchmark::State& state)
	{
		constexpr g::ClipConvention convention{g::Handedness::right, g::DepthRange::zero_to_one,
		                                       g::DepthOrder::reverse};
		using Screen = g::ScreenFrame<convention, g::frame::View>;
		const auto projection = *g::perspective_fov<convention>(1.0F, 1.5F, 0.1F, 100.0F);
		const g::Viewport<float> viewport{0.0F, 0.0F, 1920.0F, 1080.0F, g::ScreenY::down};
		float x = 935.5F;
		for (auto iteration : state)
		{
			benchmark::DoNotOptimize(x);
			benchmark::DoNotOptimize(g::screen_ray(projection, la::make_vec<float, Screen>(x, 487.5F), viewport));
		}
	}

	void picking(benchmark::State& state, float x, float y)
	{
		const auto point = [](float a, float b, float c)
		{
			return g::Point<float>{la::make_vec(a, b, c)};
		};
		const auto triangle = *g::Triangle<float>::make(point(0, 0, 0), point(1, 0, 0), point(0, 1, 0));
		const auto axis = *g::UnitDirection<float>::make(g::Direction<float>{la::make_vec(0.0F, 0.0F, -1.0F)});
		for (auto iteration : state)
		{
			benchmark::DoNotOptimize(x);
			benchmark::DoNotOptimize(y);
			const auto ray = *g::Ray<float>::make(point(x, y, 2), axis);
			benchmark::DoNotOptimize(g::intersect(ray, triangle));
		}
	}

	void covariance(benchmark::State& state)
	{
		auto map = la::identity<math::VectorSpace<3>, double>();
		const auto lengths = la::diagonal(la::make_vec(3.0, 0.0001, 0.0));
		map(1, 0) = 0.75;
		for (auto iteration : state)
		{
			benchmark::DoNotOptimize(map);
			benchmark::DoNotOptimize(la::transport_covariance(map, la::compose(lengths, lengths)));
			benchmark::DoNotOptimize(la::principal_axes(la::compose(map, lengths)));
		}
	}

	void orientation(benchmark::State& state, double scale)
	{
		for (auto iteration : state)
		{
			benchmark::DoNotOptimize(scale);
			benchmark::DoNotOptimize(g::orientation(la::make_vec(0.0, 0.0), la::make_vec(scale, scale + 1.0),
			                                        la::make_vec(scale + 1.0, scale + 2.0)));
		}
	}

	void point_bridge(benchmark::State& state)
	{
		const auto point = *math::ga::pga3::Point<float>::make(la::make_vec(1.0F, 2.0F, 3.0F), 0.5F);
		auto input = point;
		for (auto iteration : state)
		{
			benchmark::DoNotOptimize(input);
			benchmark::DoNotOptimize(math::ga::to_cga(input));
		}
	}

	void motor_bridge(benchmark::State& state)
	{
		const auto rotation = *la::UnitQuat<float>::from_axis_angle(la::make_vec(0.0F, 0.0F, 1.0F), 0.5F);
		auto input = *math::ga::pga3::Motor<float>::make(
			g::Rigid<float>{rotation, g::Displacement<float>{la::make_vec(1.0F, 2.0F, 3.0F)}});
		for (auto iteration : state)
		{
			benchmark::DoNotOptimize(input);
			benchmark::DoNotOptimize(math::ga::to_cga(input));
		}
	}
} // namespace

void register_cpu_coverage_benchmarks()
{
	benchmark::RegisterBenchmark("camera/screen_ray", camera_ray);
	benchmark::RegisterBenchmark("picking/hit", picking, 0.25F, 0.25F);
	benchmark::RegisterBenchmark("picking/miss", picking, 1.25F, 0.25F);
	benchmark::RegisterBenchmark("picking/edge", picking, 0.5F, 0.5F);
	benchmark::RegisterBenchmark("covariance/transport_axes", covariance);
	benchmark::RegisterBenchmark("orientation/separated", orientation, 2.0);
	benchmark::RegisterBenchmark("orientation/near_collinear", orientation, 1073741824.0);
	benchmark::RegisterBenchmark("ga_bridge/pga_point_to_cga", point_bridge);
	benchmark::RegisterBenchmark("ga_bridge/pga_motor_to_cga", motor_bridge);
}
