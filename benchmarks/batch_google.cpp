#include <array>
#include <benchmark/benchmark.h>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include "almond/math/batch/ga.hpp"
#include "almond/math/ga/cga3.hpp"

namespace
{
	namespace am = almond::math;
	namespace b = am::batch;
	namespace g = am::geometry;
	namespace l = am::linalg;
	using T = float;

	enum class Layout
	{
		scalar,
		aos,
		soa,
		soa_with_packing
	};

	template <typename View>
	auto soa(std::array<std::vector<T>, 3>& channels) -> View
	{
		using Descriptor = View::SoA::value_type;
		using Scalar = Descriptor::element_type;
		return *View::from_soa({
			*Descriptor::make(std::span<Scalar>{channels.front()}, channels.front().size()),
			*Descriptor::make(std::span<Scalar>{std::get<1>(channels)}, std::get<1>(channels).size()),
			*Descriptor::make(std::span<Scalar>{channels.back()}, channels.back().size()),
		});
	}

	template <typename Value, typename Single, typename Batch>
	void compare(benchmark::State& state, Layout layout, Single single, Batch batch)
	{
		using ReadView = g::SpatialSetView<const T, void, Value::role>;
		using WriteView = g::SpatialSetView<T, void, Value::role>;
		const auto count = static_cast<std::size_t>(state.range(0));
		std::vector<Value> source(count);
		std::vector<Value> output(count);
		std::array<std::vector<T>, 3> input_channels;
		std::array<std::vector<T>, 3> output_channels;
		for (auto& channel : input_channels)
		{
			channel.resize(count);
		}
		for (auto& channel : output_channels)
		{
			channel.resize(count);
		}
		for (std::size_t index = 0; index < count; ++index)
		{
			constexpr auto period = std::size_t{16};
			source.at(index) = Value{l::make_vec(static_cast<T>(index % period), 1.f, 2.f)};
		}
		const auto typed_input = ReadView::from_aos(*ReadView::AoS::make(std::span<const Value>{source}, count));
		const auto typed_output = WriteView::from_aos(*WriteView::AoS::make(std::span<Value>{output}, count));
		const auto input = soa<ReadView>(input_channels);
		const auto output_view = soa<WriteView>(output_channels);
		const auto writable_input = soa<WriteView>(input_channels);
		const auto pack = [&]
		{
			for (std::size_t index = 0; index < count; ++index)
			{
				writable_input.write(index, source.at(index));
			}
		};
		pack();
		for (auto iteration : state)
		{
			switch (layout)
			{
				case Layout::scalar:
					for (std::size_t index = 0; index < count; ++index)
					{
						output.at(index) = single(source.at(index));
					}
					break;
				case Layout::aos:
					if (!batch(typed_input, typed_output))
					{
						state.SkipWithError("AoS transform rejected the fixture");
						return;
					}
					break;
				case Layout::soa_with_packing:
					pack();
					[[fallthrough]];
				case Layout::soa:
					if (!batch(input, output_view))
					{
						state.SkipWithError("SoA transform rejected the fixture");
						return;
					}
					if (layout == Layout::soa_with_packing)
					{
						for (std::size_t index = 0; index < count; ++index)
						{
							output.at(index) = output_view.read(index);
						}
					}
					break;
			}
			benchmark::ClobberMemory();
		}
		state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(count));
	}

	template <typename Value, typename Single, typename Batch>
	void register_comparison(const std::string& name, Single single, Batch batch)
	{
		constexpr std::array layouts{
			std::pair{"scalar", Layout::scalar},
			std::pair{"aos", Layout::aos},
			std::pair{"soa", Layout::soa},
			std::pair{"soa_with_packing", Layout::soa_with_packing},
		};
		for (const auto& [suffix, layout] : layouts)
		{
			benchmark::RegisterBenchmark((name + "/" + suffix).c_str(),
			                             [=](benchmark::State& state)
			                             {
											 compare<Value>(state, layout, single, batch);
										 })
				->Arg(1)
				->Arg(8)
				->Arg(1024)
				->Arg(65536);
		}
	}

} // namespace

void register_batch_benchmarks()
{
	const auto rotation = *l::UnitQuat<T>::from_axis_angle(l::make_vec(0.f, 0.f, 1.f), 0.5f);
	const g::Rigid<T> rigid{rotation, g::Displacement<T>{l::make_vec(1.f, 2.f, 3.f)}};
	auto affine = to_affine(rigid);
	affine.linear(1, 1) *= 2.f;
	register_comparison<g::Point<T>>(
		"affine_points",
		[=](auto value)
		{
			return transform_point(affine, value);
		},
		[=](const auto& input, const auto& output)
		{
			return b::transform_points(affine, input, output);
		});
	register_comparison<g::Normal<T>>(
		"affine_normals",
		[=](auto value)
		{
			return *transform_normal(affine, value);
		},
		[=](const auto& input, const auto& output)
		{
			return b::transform_normals(affine, input, output);
		});

	const am::ga::ega3::Rotor<T> rotor{rotation};
	register_comparison<g::Direction<T>>(
		"ega_rotor",
		[=](auto value)
		{
			return apply(rotor, value);
		},
		[=](const auto& input, const auto& output)
		{
			return b::rotate_directions(rotor, input, output);
		});

	const auto motor = *am::ga::pga3::Motor<T>::make(rigid);
	register_comparison<g::Point<T>>(
		"pga_motor",
		[=](auto value)
		{
			return *apply(motor, *am::ga::pga3::Point<T>::make(value.coordinates()))->cartesian();
		},
		[=](const auto& input, const auto& output)
		{
			return b::transform_points(motor, input, output);
		});

	const auto similarity = *g::Similarity<T>::make(rigid, 2.f);
	const auto conformal = *am::ga::cga3::ConformalMap<T>::from_similarity(similarity);
	register_comparison<g::Point<T>>(
		"cga_similarity",
		[=](auto value)
		{
			return std::get<am::ga::cga3::Point<T>>(*apply(conformal, *am::ga::cga3::Point<T>::make(value)))
			    .cartesian();
		},
		[=](const auto& input, const auto& output)
		{
			return b::transform_cga_points(similarity, input, output);
		});
}
