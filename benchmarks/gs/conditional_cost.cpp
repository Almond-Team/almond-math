// Standalone comparison of identical (row,time,direction) tuples. No viewer,
// GPU, graph or allocations in the timed operations.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "almond/math/gs/conditional.hpp"
#include "cost.hpp"

namespace
{
	using namespace almond::math;
	using Model = gs::Gaussian7D<float>;
	using Direction = Model::Unit;

	template <class T>
	auto value(std::expected<T, NumericError> result) -> T
	{
		if (!result)
			std::abort();
		return std::move(*result);
	}
	struct Record
	{
		Model::Blocks blocks;
		float alpha;
		std::uint64_t id;
	};
	auto run(std::size_t n, std::size_t eyes, std::size_t instants) -> bool
	{
		constexpr std::array<float, 4> times{-.75f, -.2f, .25f, .9f};
		std::vector<Direction> directions;
		for (std::size_t i = 0; i < eyes; ++i)
			directions.push_back(value(gs::orthographic_condition(
				geometry::Direction<float>{linalg::make_vec(-.6f + .35f * float(i), .3f, 1.f)})));
		std::vector<Record> inputs(n);
		std::vector<Model> models;
		models.reserve(n);
		for (std::size_t i = 0; i < n; ++i)
		{
			auto& [b, alpha, id] = inputs[i];
			id = i + 31;
			alpha = .3f + float(i % 18) * .025f;
			b.xx = linalg::identity<Model::X, float>();
			b.xx(0, 0) = 1.2f;
			b.xx(1, 1) = .85f;
			b.uu = linalg::identity<Model::U, float>();
			b.uu(0, 1) = b.uu(1, 0) = .5f;
			b.xu(0, 1) = .1f + .003f * float(i % 55);
			b.xu(0, 0) = .3f;
			b.xu(1, 2) = .1f;
			b.xu(2, 1) = -.15f;
			b.mean_x = linalg::make_vec(.05f * float(i % 27), .01f * float(i % 19), 1.5f);
			b.mean_u[0] = .05f * float(i % 9);
			b.mean_u[1] = -.45f;
			b.mean_u[2] = .34f;
			models.push_back(value(Model::from_blocks(b, alpha, id)));
		}
		std::vector<Model::Sample> output(n * eyes * instants), reference(output.size());
		const auto bytes = inputs.capacity() * sizeof(Record) + models.capacity() * sizeof(Model) +
		                   (output.capacity() + reference.capacity()) * sizeof(Model::Sample) +
		                   directions.capacity() * sizeof(Direction) + sizeof(times);
		auto index = [&](std::size_t i, std::size_t t, std::size_t d)
		{
			return (i * instants + t) * eyes + d;
		};
		auto all = [&](auto function)
		{
			for (std::size_t i = 0; i < n; ++i)
				for (std::size_t t = 0; t < instants; ++t)
					for (std::size_t d = 0; d < eyes; ++d)
						output[index(i, t, d)] = function(i, t, d);
		};
		auto direct = [&]
		{
			all(
				[&](auto i, auto t, auto d)
				{
					const auto& row = inputs[i];
					return value(
						value(Model::from_blocks(row.blocks, row.alpha, row.id)).evaluate(times[t], directions[d]));
				});
		};
		auto prepare = [&]
		{
			for (std::size_t i = 0; i < n; ++i)
			{
				const auto& row = inputs[i];
				models[i] = value(Model::from_blocks(row.blocks, row.alpha, row.id));
			}
		};
		auto prepared = [&]
		{
			all(
				[&](auto i, auto t, auto d)
				{
					return value(models[i].evaluate(times[t], directions[d]));
				});
		};
		auto temporal = [&]
		{
			for (std::size_t i = 0; i < n; ++i)
				for (std::size_t t = 0; t < instants; ++t)
				{
					auto stage = value(models[i].at_time(times[t]));
					for (std::size_t d = 0; d < eyes; ++d)
						output[index(i, t, d)] = value(stage.evaluate(directions[d]));
				}
		};
		auto angular = [&]
		{
			for (std::size_t i = 0; i < n; ++i)
				for (std::size_t d = 0; d < eyes; ++d)
				{
					auto stage = value(models[i].at_direction(directions[d]));
					for (std::size_t t = 0; t < instants; ++t)
						output[index(i, t, d)] = value(stage.evaluate(times[t]));
				}
		};
		auto validate = [&]()
		{
			double max_error{};
			auto compare = [&](double a, double b)
			{
				if (!std::isfinite(a) || !std::isfinite(b))
					std::abort();
				max_error = std::max(max_error, std::abs(a - b));
			};
			for (std::size_t i = 0; i < reference.size(); ++i)
			{
				const auto& a = output[i];
				const auto& b = reference[i];
				if (a.id != b.id || a.rank != b.rank)
					std::abort();
				compare(a.alpha, b.alpha);
				compare(a.log_peak, b.log_peak);
				compare(a.time_weight * a.direction_weight, b.time_weight * b.direction_weight);
				for (std::size_t k = 0; k < 3; ++k)
				{
					compare(a.mean[k], b.mean[k]);
					for (std::size_t j = 0; j < 3; ++j)
						compare(a.covariance(k, j), b.covariance(k, j));
				}
			}
			if (max_error > 2.e-5)
				std::abort();
			return max_error;
		};
		direct();
		reference = output;
		for (int r = -3; r < 15; ++r)
		{
			auto measure = [&](const char* name, auto function, std::size_t preparations, std::size_t partials,
			                   bool check_prepare = false)
			{
				const auto ns = gs_bench::elapsed_ns(function);
				if (check_prepare)
					prepared();
				auto error = validate();
				if (r >= 0)
					std::printf("%zu,%zu,%zu,%d,%s,%lld,%zu,%zu,%zu,%zu,%.9g\n", n, eyes, instants, r, name,
					            static_cast<long long>(ns), preparations, partials, check_prepare ? 0 : output.size(),
					            bytes, error);
			};
			measure("direct", direct, output.size(), 0);
			measure("prepare", prepare, n, 0, true);
			measure("joint", prepared, 0, 0);
			measure("time_first", temporal, 0, n * instants);
			measure("direction_first", angular, 0, n * eyes);
		}
		return true;
	}
} // namespace
int main()
{
	std::puts("rows,eyes,times,repeat,path,ns,preparations,partial_slices,samples,payload_bytes,max_abs");
	for (const auto n : {32U, 4096U})
		for (const auto eyes : {1U, 4U})
			for (const auto times : {1U, 4U})
				if (!run(n, eyes, times))
					return 1;
	return 0;
}
