#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>

#include "almond/math/graphics.hpp"

namespace
{
	namespace am = almond::math;
	namespace g = am::geometry;
	namespace l = am::linalg;
	using Model = g::frame::Object;
	using Scene = g::frame::World;
	using Camera = g::frame::View;
	constexpr g::ClipConvention convention{g::Handedness::right, g::DepthRange::zero_to_one, g::DepthOrder::forward};

	template <typename From, typename To>
	auto homogeneous(const g::Affine<double, From, To>& map)
		-> l::LinearMap<am::VectorSpace<4, From>, am::VectorSpace<4, To>, double>
	{
		l::LinearMap<am::VectorSpace<4, From>, am::VectorSpace<4, To>, double> result;
		constexpr auto dimension = l::Vec3<double>::shape_type::size;
		for (std::size_t row = 0; row < dimension; ++row)
		{
			for (std::size_t column = 0; column < dimension; ++column)
			{
				result(row, column) = map.linear(row, column);
			}
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			result(row, dimension) = map.translation.coordinates()[row];
		}
		result(dimension, dimension) = 1.0;
		return result;
	}

	auto camera_pipeline() -> bool
	{
		constexpr auto half = 0.5;
		using Vertex = g::Point<double, Model>;
		const std::array positions{
			Vertex{l::make_vec<double, Model>(1.0, 1.0, half)},
			Vertex{l::make_vec<double, Model>(0.0, 1.0, half)},
			Vertex{l::make_vec<double, Model>(1.0, 0.0, half)},
		};
		constexpr std::array<std::uint32_t, 3> indices{0, 1, 2};
		using Points = g::PointSetView<const double, Model>;
		const auto view = Points::AoS::make(std::span{positions}, positions.size());
		if (!view)
		{
			return false;
		}
		const auto mesh = g::MeshView<double, Model>::make(Points::from_aos(*view), std::span{indices});
		const auto camera =
			g::look_at<convention.handedness>(g::Point<double, Scene>{l::make_vec<double, Scene>(1.0, 0.0, 2.0)},
			                                  g::Point<double, Scene>{l::make_vec<double, Scene>(1.0, 0.0, 1.0)},
			                                  g::Direction<double, Scene>{l::make_vec<double, Scene>(0.0, 1.0, 0.0)});
		constexpr g::Frustum<double> bounds{-1.0, 2.0, -1.0, 1.0, 1.0, 10.0};
		const auto projection = g::perspective<convention>(bounds);
		if (!mesh || !camera || !projection)
		{
			return false;
		}
		g::Affine<double, Model, Scene> model;
		model.linear(0, 0) = 2.0;
		model.linear(1, 1) = 3.0;
		model.linear(2, 2) = 4.0;
		model.translation = g::Displacement<double, Scene>{l::make_vec<double, Scene>(1.0, -2.0, -6.0)};
		const auto local = mesh->vertices(0).front();
		const auto world = g::transform_point(model, local);
		const auto in_view = g::transform_point(*camera, world);
		const auto normal =
			g::transform_normal(model, g::Normal<double, Model>{l::make_vec<double, Model>(1.0, 1.0, 0.0)});
		const auto mvp =
			l::compose(projection->matrix, l::compose(homogeneous(g::to_affine(*camera)), homogeneous(model)));
		const auto clip = l::apply(mvp, l::make_vec<double, Model>(1.0, 1.0, half, 1.0));
		constexpr g::Viewport<double> viewport{10.0, 20.0, 800.0, 600.0, g::ScreenY::down};
		const auto screen = g::project(*projection, in_view, viewport);
		const auto inverse_model = g::try_inverse(model);
		if (!normal || !screen || !inverse_model)
		{
			return false;
		}
		const auto screen_to_view = g::unproject(*projection, *screen, viewport);
		if (!screen_to_view)
		{
			return false;
		}
		const auto recovered =
			g::transform_point(*inverse_model, g::transform_point(g::inverse(*camera), *screen_to_view));

		// Golden values from GLM for the same right-handed zero-to-one projection and viewport.
		const auto expected_world = l::make_vec<double, Scene>(3.0, 1.0, -4.0);
		const auto expected_normal = l::make_vec<double, Scene>(half, 1.0 / 3.0, 0.0);
		const auto expected_clip =
			l::make_vec<double, g::ClipFrame<convention, Camera>>(-2.0 / 3.0, 1.0, 50.0 / 9.0, 6.0);
		const auto expected_screen =
			l::make_vec<double, g::ScreenFrame<convention, Camera>>(3290.0 / 9.0, 270.0, 25.0 / 27.0);
		constexpr auto tolerance = 1e-10;
		return l::distance(world.coordinates(), expected_world) < tolerance &&
		       l::distance(normal->coordinates(), expected_normal) < tolerance &&
		       l::distance(clip, expected_clip) < tolerance &&
		       l::distance(clip, g::to_clip(*projection, in_view)) < tolerance &&
		       l::distance(screen->coordinates(), expected_screen) < tolerance &&
		       l::distance(recovered.coordinates(), local.coordinates()) < tolerance;
	}
} // namespace

auto main() -> int
{
	if (camera_pipeline())
	{
		return EXIT_SUCCESS;
	}
	std::fputs("CPU graphics pipeline disagrees with the reference.\n", stderr);
	return EXIT_FAILURE;
}
