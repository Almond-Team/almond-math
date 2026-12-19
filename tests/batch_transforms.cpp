#include <array>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <span>
#include <variant>

#include "almond/math/batch.hpp"
#include "almond/math/batch/ga.hpp"
#include "almond/math/ga/cga3.hpp"
#include "batch_reference.hpp"
#include "runtime_cases.hpp"

namespace
{
	namespace am = almond::math;
	namespace g = am::geometry;
	namespace b = am::batch;
	namespace l = am::linalg;
	namespace ref = am::tests::reference;

	auto check_oracle() -> bool
	{
		const auto p = ref::point(1);
		auto bad = ref::matrix;
		std::swap(bad[1][0], bad[1][2]);
		const auto wrong = ref::affine(bad, p);
		const auto expected = ref::affine(ref::matrix, p);
		auto missing = expected;
		missing.back() = std::numeric_limits<double>::quiet_NaN();
		return !ref::matches<double>(expected, wrong) && !ref::matches<float>(expected, wrong) &&
		       !ref::matches<double>(expected, missing) &&
		       ref::matches<double>({3, -1, 2}, ref::affine(ref::matrix, {}));
	}

	template <typename View, typename T>
	auto aos(std::span<T> values, std::size_t count, std::size_t stride = 1) -> View
	{
		using Descriptor = View::AoS;
		return View::from_aos(*Descriptor::make(std::span<typename Descriptor::element_type>{values}, count, stride));
	}

	template <typename View, typename T, std::size_t Storage>
	auto soa(std::array<std::array<T, Storage>, 3>& channels, std::size_t count, std::size_t stride) -> View
	{
		using Channel = View::SoA::value_type;
		using Element = Channel::element_type;
		return *View::from_soa({
			*Channel::make(std::span<Element>{channels.front()}, count, stride),
			*Channel::make(std::span<Element>{std::get<1>(channels)}, count, stride),
			*Channel::make(std::span<Element>{channels.back()}, count, stride),
		});
	}

	template <typename T>
	auto affine_batch() -> bool
	{
		constexpr std::size_t count = 7;
		constexpr std::size_t stride = 2;
		g::Affine<T> map;
		map.linear(0, 0) = T{2};
		map.linear(1, 1) = T{4};
		map.linear(2, 2) = T{1};
		map.translation = g::Displacement<T>{l::make_vec(T{1}, T{0}, T{0})};
		std::array<g::Point<T>, count> input{};
		std::array<g::Point<T>, count> output{};
		std::array<std::array<T, count * stride>, 3> input_channels{};
		std::array<std::array<T, count * stride>, 3> output_channels{};
		const auto packed = soa<g::PointSetView<T>>(input_channels, count, stride);
		const auto unpacked = soa<g::PointSetView<T>>(output_channels, count, stride);
		for (std::size_t index = 0; index < count; ++index)
		{
			input.at(index) = g::Point<T>{l::make_vec(static_cast<T>(index), T{1}, T{2})};
			packed.write(index, input.at(index));
		}
		if (!b::transform_points(map, aos<g::PointSetView<const T>>(std::span<g::Point<T>>{input}, count),
		                         aos<g::PointSetView<T>>(std::span<g::Point<T>>{output}, count)) ||
		    !b::transform_points(map, soa<g::PointSetView<const T>>(input_channels, count, stride), unpacked))
		{
			return false;
		}
		for (std::size_t index = 0; index < count; ++index)
		{
			const auto expected = g::transform_point(map, input.at(index));
			if (l::distance(expected.coordinates(), output.at(index).coordinates()) != T{} ||
			    l::distance(expected.coordinates(), unpacked.read(index).coordinates()) != T{})
			{
				return false;
			}
		}

		std::array<g::Normal<T>, count> normals;
		std::array<g::Normal<T>, count> results{};
		normals.fill(g::Normal<T>{l::make_vec(T{1}, T{2}, T{3})});
		const auto normal_source = aos<b::NormalSetView<const T>>(std::span<g::Normal<T>>{normals}, count);
		const auto normal_target = aos<b::NormalSetView<T>>(std::span<g::Normal<T>>{results}, count);
		const auto expected = g::transform_normal(map, normals.back());
		const auto normal_status = b::transform_normals(map, normal_source, normal_target);
		const auto packed_normals = soa<b::NormalSetView<T>>(input_channels, count, 1);
		const auto unpacked_normals = soa<b::NormalSetView<T>>(output_channels, count, 1);
		for (std::size_t index = 0; index < count; ++index)
		{
			packed_normals.write(index, normals.at(index));
		}
		const auto soa_status =
			b::transform_normals(map, soa<b::NormalSetView<const T>>(input_channels, count, 1), unpacked_normals);
		const auto output_normal = results.back();
		map.linear(1, 1) = T{};
		const auto singular = b::transform_normals(map, normal_source, normal_target);
		const auto empty = b::transform_normals(map, soa<b::NormalSetView<const T>>(input_channels, 0, 1),
		                                        soa<b::NormalSetView<T>>(output_channels, 0, 1));
		return empty && expected && normal_status && soa_status && !singular &&
		       singular.error().numeric == am::NumericError::singular &&
		       l::distance(expected->coordinates(), unpacked_normals.read(count - 1).coordinates()) == T{} &&
		       l::distance(expected->coordinates(), output_normal.coordinates()) == T{} &&
		       l::distance(output_normal.coordinates(), results.back().coordinates()) == T{};
	}

	auto aliasing() -> bool
	{
		g::Affine<double> map = to_affine(
			g::Rigid<double>{l::UnitQuat<double>::identity(), g::Displacement<double>{l::make_vec(1.0, 0.0, 0.0)}});
		std::array<g::Point<double>, 3> data{};
		std::span<g::Point<double>> all{data};
		const auto first_two = aos<g::PointSetView<const double>>(all.first(2), 2);
		const auto last_two = aos<g::PointSetView<double>>(all.last(2), 2);
		const auto one = aos<g::PointSetView<double>>(all.first(1), 1);
		const auto overlap = b::transform_points(map, first_two, last_two);
		const auto wrong_size = b::transform_points(map, first_two, one);
		const auto untouched = l::length(data.back().coordinates()) == 0.0;
		const auto exact = b::transform_points(map, first_two, aos<g::PointSetView<double>>(all.first(2), 2));
		const auto empty = b::transform_points(map, aos<g::PointSetView<const double>>(all.first(0), 0),
		                                       aos<g::PointSetView<double>>(all.first(0), 0));
		return !overlap && overlap.error().kind == b::BatchErrorKind::overlap && !wrong_size &&
		       wrong_size.error().kind == b::BatchErrorKind::size_mismatch && untouched && exact && empty &&
		       l::distance(data.front().coordinates(), l::make_vec(1.0, 0.0, 0.0)) == 0.0;
	}

	template <typename Input, typename Output>
	auto agrees_with_single(auto transform, auto scalar, std::size_t count, std::size_t stride) -> bool
	{
		using T = Input::coefficient_type;
		using From = Input::frame_type;
		using To = Output::frame_type;
		using ReadView = g::SpatialSetView<const T, From, Input::role>;
		using MutableInput = g::SpatialSetView<T, From, Input::role>;
		using WriteView = g::SpatialSetView<T, To, Output::role>;
		std::array<Input, 257> input{};
		std::array<Output, 257> output{};
		std::array<std::array<T, 2uz * 257>, 3> input_channels{};
		std::array<std::array<T, 2uz * 257>, 3> result_channels{};
		const auto packed = soa<MutableInput>(input_channels, count, stride);
		const auto unpacked = soa<WriteView>(result_channels, count, 1);
		for (std::size_t index = 0; index < count; ++index)
		{
			const auto [x, y, z] = ref::point(index);
			input.at(index) = Input{l::make_vec<T, From>(static_cast<T>(x), static_cast<T>(y), static_cast<T>(z))};
			packed.write(index, input.at(index));
		}
		if (!transform(aos<ReadView>(std::span<Input>{input}, count),
		               aos<WriteView>(std::span<Output>{output}, count)) ||
		    !transform(soa<ReadView>(input_channels, count, stride), unpacked))
		{
			return false;
		}
		constexpr auto tolerance = T{128} * std::numeric_limits<T>::epsilon();
		for (std::size_t index = 0; index < count; ++index)
		{
			const auto expect = scalar(input.at(index));
			if (!(l::distance(expect.coordinates(), output.at(index).coordinates()) <= tolerance &&
			      l::distance(expect.coordinates(), unpacked.read(index).coordinates()) <= tolerance))
			{
				return false;
			}
		}
		return true;
	}

	template <typename T>
	auto ga_batch(std::size_t count, std::size_t stride) -> bool
	{
		using From = g::frame::Object;
		using To = g::frame::World;
		namespace ga = am::ga;
		const auto rotation =
			l::UnitQuat<T, From, To>::from_axis_angle(l::make_vec<T, From>(T{}, T{1}, T{}), T{1} / T{2});
		if (!rotation)
		{
			return false;
		}
		const g::Rigid<T, From, To> rigid{*rotation, g::Displacement<T, To>{l::make_vec<T, To>(T{1}, T{2}, T{3})}};
		const ga::ega3::Rotor<T, From, To> rotor{*rotation};
		const auto motor = ga::pga3::Motor<T, From, To>::make(rigid);
		const auto similarity = g::Similarity<T, From, To>::make(rigid, T{2});
		if (!motor || !similarity)
		{
			return false;
		}
		const auto conformal = ga::cga3::ConformalMap<T, From, To>::from_similarity(*similarity);
		if (!conformal)
		{
			return false;
		}
		return agrees_with_single<g::Direction<T, From>, g::Direction<T, To>>(
				   [&](const auto& source, const auto& target)
				   {
					   return b::rotate_directions(rotor, source, target);
				   },
				   [&](auto direction)
				   {
					   return apply(rotor, direction);
				   },
				   count, stride) &&
		       agrees_with_single<g::Point<T, From>, g::Point<T, To>>(
				   [&](const auto& source, const auto& target)
				   {
					   return b::transform_points(*motor, source, target);
				   },
				   [&](auto point)
				   {
					   return *apply(*motor, *ga::pga3::Point<T, From>::make(point.coordinates()))->cartesian();
				   },
				   count, stride) &&
		       agrees_with_single<g::Point<T, From>, g::Point<T, To>>(
				   [&](const auto& source, const auto& target)
				   {
					   return b::transform_cga_points(*similarity, source, target);
				   },
				   [&](auto point)
				   {
					   return std::get<ga::cga3::Point<T, To>>(
								  *apply(*conformal, *ga::cga3::Point<T, From>::make(point)))
					       .cartesian();
				   },
				   count, stride);
	}

	template <typename T>
	auto all_actions() -> bool
	{
		g::Affine<T> map{};
		for (std::size_t r = 0; r < 3; ++r)
			for (std::size_t c = 0; c < 3; ++c)
				map.linear(r, c) = static_cast<T>(ref::matrix.at(r).at(c));
		map.translation = g::Displacement<T>{l::make_vec(T{3}, T{-1}, T{2})};
		for (const auto count : {0U, 1U, 2U, 3U, 4U, 5U, 7U, 8U, 9U, 15U, 16U, 17U, 31U, 32U, 33U, 257U})
		{
			for (const auto stride : {1U, 2U})
			{
				if (!ga_batch<T>(count, stride) ||
				    !agrees_with_single<g::Point<T>, g::Point<T>>(
						[&](auto in, auto out)
						{
							return b::transform_points(map, in, out);
						},
						[&](auto p)
						{
							return g::transform_point(map, p);
						},
						count, stride) ||
				    !agrees_with_single<g::Normal<T>, g::Normal<T>>(
						[&](auto in, auto out)
						{
							return b::transform_normals(map, in, out);
						},
						[&](auto p)
						{
							return *g::transform_normal(map, p);
						},
						count, stride))
					return false;
			}
		}
		return true;
	}
} // namespace

auto almond::math::tests::batch_transforms() -> bool
{
	if (check_oracle() && batch_boundaries() && affine_batch<float>() && affine_batch<double>() && aliasing() &&
	    all_actions<float>() && all_actions<double>())
	{
		return true;
	}
	std::fputs("Affine batch or alias checks failed.\n", stderr);
	return false;
}
