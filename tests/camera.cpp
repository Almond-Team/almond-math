#include <cmath>
#include <limits>

#include "almond/math/graphics.hpp"
#include "runtime_cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		using namespace geometry;
		using linalg::make_vec;

		template <typename A, typename B>
		concept Mixable = requires(A a, B b) { graphics::mix(a, b, 0.5); };
		static_assert(!Mixable<graphics::Srgb<double>, graphics::LinearRgb<double>>);

		auto colors() -> bool
		{
			using graphics::Srgb;
			const auto black = Srgb<double>::make(make_vec(0.0, 0.0, 0.0));
			const auto white = Srgb<double>::make(make_vec(1.0, 1.0, 1.0));
			constexpr auto threshold = 0.04045;
			const auto at_break = Srgb<double>::make(make_vec(threshold, threshold, threshold));
			if (!black || !white || !at_break)
			{
				return false;
			}
			const auto middle = graphics::mix(graphics::to_linear(*black), graphics::to_linear(*white), 0.5);
			const auto x_axis = make_vec(1.0, 0.0, 0.0);
			constexpr auto expected = 0.7353569830524495;
			constexpr auto tolerance = 1e-12;
			return middle && std::abs(linalg::dot(middle->channels(), x_axis) - 0.5) <= tolerance &&
			       std::abs(linalg::dot(graphics::to_srgb(*middle).channels(), x_axis) - expected) <= tolerance &&
			       std::abs(linalg::dot(graphics::to_linear(*at_break).channels(), x_axis) - threshold / 12.92) <=
			           tolerance &&
			       linalg::dot(graphics::to_linear(*black).channels(), x_axis) == 0.0 &&
			       linalg::dot(graphics::to_linear(*white).channels(), x_axis) == 1.0;
		}

		template <ClipConvention Convention>
		auto camera_round_trip() -> bool
		{
			using Camera = frame::View;
			using Scene = frame::World;
			constexpr auto sign = Convention.handedness == Handedness::right ? -1.0 : 1.0;
			constexpr auto near_distance = 1.0;
			constexpr auto far_distance = 9.0;
			constexpr auto tolerance = 128.0 * std::numeric_limits<double>::epsilon();
			constexpr Frustum<double> bounds{-1.0, 2.0, -0.5, 1.0, near_distance, far_distance};
			constexpr Viewport<double> up{10.0, 20.0, 640.0, 480.0, ScreenY::up};
			constexpr Viewport<double> down{10.0, 20.0, 640.0, 480.0, ScreenY::down};
			const auto world_up = make_vec<double, Scene>(0.0, 1.0, 0.0);
			const auto direction = Point<double, Scene>{make_vec<double, Scene>(0.0, 0.0, sign)};
			const auto view =
				look_at<Convention.handedness>(Point<double, Scene>{}, direction, Direction<double, Scene>{world_up});
			const auto invalid_view = look_at<Convention.handedness>(Point<double, Scene>{}, direction,
			                                                         Direction<double, Scene>{direction.coordinates()});
			const auto projection = perspective<Convention>(bounds);
			const auto ortho = orthographic<Convention>(bounds);
			if (!projection || !ortho || !view || invalid_view)
			{
				return false;
			}
			const auto near_point = Point<double, Camera>{make_vec<double, Camera>(0.0, 0.0, sign * near_distance)};
			const auto far_point = Point<double, Camera>{make_vec<double, Camera>(0.0, 0.0, sign * far_distance)};
			const auto sample =
				transform_point(*view, Point<double, Scene>{make_vec<double, Scene>(1.0, 0.5, sign * 2.0)});
			const auto screen_up = project(*projection, sample, up);
			const auto screen_down = project(*projection, sample, down);
			const auto at_near = to_ndc(to_clip(*projection, near_point));
			const auto at_far = to_ndc(to_clip(*ortho, far_point));
			if (!screen_up || !screen_down || !at_near || !at_far)
			{
				return false;
			}
			const auto recovered = unproject(*projection, *screen_down, down);
			const auto bad_weight = project(*projection, Point<double, Camera>{}, up);
			const auto bad_viewport = project(*projection, sample, Viewport<double>{0, 0, 0, 1, ScreenY::up});
			constexpr auto lowest = Convention.depth == DepthRange::zero_to_one ? 0.0 : -1.0;
			constexpr auto positive_forward = Convention.order == DepthOrder::forward;
			const auto screen_y = make_vec<double, ScreenFrame<Convention, Camera>>(0.0, 1.0, 0.0);
			const auto depth_axis = make_vec<double, NdcFrame<Convention, Camera>>(0.0, 0.0, 1.0);
			const auto sum_y = linalg::dot(screen_up->coordinates() + screen_down->coordinates(), screen_y);
			return recovered && linalg::distance(recovered->coordinates(), sample.coordinates()) < tolerance &&
			       std::abs(linalg::dot(at_near->coordinates(), depth_axis) - (positive_forward ? lowest : 1.0)) <
			           tolerance &&
			       std::abs(linalg::dot(at_far->coordinates(), depth_axis) - (positive_forward ? 1.0 : lowest)) <
			           tolerance &&
			       std::abs(sum_y - (2.0 * up.y) - up.height) < tolerance * up.height && !bad_weight &&
			       bad_weight.error() == NumericError::zero_weight && !bad_viewport;
		}
	} // namespace

	auto graphics_camera() -> bool
	{
		return colors() &&
		       camera_round_trip<ClipConvention{Handedness::right, DepthRange::zero_to_one, DepthOrder::forward}>() &&
		       camera_round_trip<ClipConvention{Handedness::left, DepthRange::zero_to_one, DepthOrder::reverse}>() &&
		       camera_round_trip<ClipConvention{Handedness::right, DepthRange::negative_one_to_one,
		                                        DepthOrder::reverse}>() &&
		       camera_round_trip<ClipConvention{Handedness::left, DepthRange::negative_one_to_one,
		                                        DepthOrder::forward}>();
	}
} // namespace almond::math::tests
