#pragma once

#include <cstring>

#include "almond/math/gpu/fractal_flame.hpp"
#include "suite.hpp"

namespace gpu_tests::flames
{
	namespace api = almond::math::gpu::fractals;
	namespace fr = almond::math::fractals;
	namespace fl = fr::flame;
	struct Fixture
	{
		api::FlamePlan job;
		std::array<Dispatch, 3> passes;
		Words expected;
		unsigned n;
		Fixture(unsigned count, bool local, bool overflow, unsigned limit = 11, bool split = true, unsigned group = 64)
			: n(count)
		{
			using namespace almond::math;
			const auto select =
				fr::MapSelection::make(
					fr::MapWeights::make(std::array{1., 3., 5.}, std::array{0., 1., 1., 1., 0., 1., 1., 1., 0.})
						.value())
					.value();
			std::vector<fl::Chain<float, 2>> lanes(count);
			for (unsigned i = 0; i < count; ++i)
				lanes[i].id = 197 + i;
			std::array<fl::Map<float, 2>, 3> maps{};
			for (unsigned i = 0; i < 3; ++i)
			{
				maps[i].before.translation =
					geometry::Displacement<float, void, 2>{linalg::make_vec(.125f * i, -.125f)};
				maps[i].variations = {{fl::Kind::linear, .5f}, {fl::Kind::blur, .125f}};
				maps[i].color = .5f * i;
				maps[i].speed = 1;
				maps[i].opacity = i ? .5f : 1.f;
			}
			fl::Map<float, 2> final;
			final.variations = {{fl::Kind::blur}};
			final.speed = 0;
			const fl::Series<float, 2> series{select, maps, {19, 27}, 3, &final};
			const api::Histogram2 grid{1, 1, 7, 3, {-2, -2}, {.25f, .25f}, local, group};
			job = api::prepare_flame<2>(series, lanes, split ? 5 : limit, limit, grid).value();
			const auto dst = job.words[10];
			const api::Range a{1, 0, job.words.size() * 4}, b{2, 0, job.output_words * 4};
			require(job.validate(a, b) && !job.validate({1, 0, job.table_end * 4 - 4}, b) &&
			            !job.validate(a, {1, 0, b.capacity}) && !job.validate(a, {2, 0, b.capacity - 1}),
			        "flame preflight");
			api::Limits caps{};
			caps.shared_bytes = 5119;
			require(!job.validate(a, b, caps), "flame shared memory");
			caps.shared_bytes = 5120;
			caps.max_width = 32;
			require(job.validate(a, b, caps).has_value() == (group == 32), "flame group");
			job.words[10] = job.output_words + 1;
			require(!job.validate(a, b), "flame out of range bins");
			job.words[10] = dst;
			if (overflow)
				job.words[19] = UINT32_MAX;
			expected.resize(job.output_words);
			expected[0] = overflow;
			expected[dst] = job.words[19];
			for (unsigned i = 0; i < count; ++i)
			{
				unsigned k = 8 + 16 * i;
				auto& chain = lanes[i];
				auto ok = series.advance(chain, limit,
				                         [&](auto, auto, auto, const auto& obs)
				                         {
											 ++expected[k + 11];
											 ++expected[dst];
											 const auto weight = unsigned(obs.opacity * 256);
											 expected[dst + 1] += weight;
											 expected[dst + 2 + unsigned(obs.color * 2)] += weight;
										 });
				require(ok.has_value(), "reference chain");
				expected[k] = chain.id;
				expected[k + 1] = unsigned(*chain.previous);
				expected[k + 2] = limit;
				expected[k + 3] = 1;
				for (unsigned j = 0; j < 2; ++j)
					expected[k + 4 + j] = std::bit_cast<unsigned>(chain.point.position.coordinates()[j]);
				expected[k + 8] = std::bit_cast<unsigned>(chain.point.color);
				expected[k + 9] = std::bit_cast<unsigned>(chain.point.opacity);
			}
			passes = {Dispatch{0, job.clear_groups}, Dispatch{1, job.groups}, Dispatch{2, job.groups}};
		}
		auto pipeline(const Path& path) const -> Pipeline
		{
			Pipeline p{path, job.group};
			p.resident = std::span{passes}.first(job.words[14] == job.words[15] ? 2 : 3);
			return p;
		}
		template <class Consumer>
		void compare(const Words& data, Consumer consume) const
		{
			for (unsigned i = 0; i < n; ++i)
				for (unsigned k = 0; k < 16; ++k)
				{
					const auto pos = 8 + 16 * i + k;
					consume(i, k, expected[pos], data[pos], k >= 4 && k <= 7);
				}
			consume(0, 16, expected[0], data[0], false);
			for (unsigned j = 0; j < 5; ++j)
			{
				const auto k = job.words[10] + j;
				consume(0, 17 + j, expected[k], data[k], false);
			}
		}
	};
} // namespace gpu_tests::flames
