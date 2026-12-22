#pragma once

#include <vector>

#include "almond/math/dynamics/batch.hpp"
#include "almond/math/dynamics/checkpoint.hpp"
#include "almond/math/graph.hpp"

namespace almond::math::dynamics
{
	struct Request
	{
		Identity identity;
		std::size_t count;
		StepIndex limit;
		std::uint64_t specialization{};
	};

	template <class S>
	struct Block
	{
		std::vector<Sample<Orbit<S>>> lanes;
		Identity identity{};
		StepIndex limit{}, transitions{};
		bool initialized{};
		StepIndex begin{};
	};

	template <class X>
	using Seeds = StridedSpan<const Sample<X>>;

	/// Pure block operation. An empty initial prefix is distinct from a populated zero-step block.
	template <class S, class X, class Map, class P, class Inspect>
	[[nodiscard]] auto compute_block(Seeds<X> input, Request request, const Block<S>& previous, const Map& map,
	                                 const P& p, const Inspect& inspect) -> std::expected<Block<S>, graph::Error>
	{
		if (input.size() != request.count || (previous.initialized && previous.lanes.size() != input.size()))
			return std::unexpected(graph::Error::shape);
		if (previous.initialized && (previous.identity != request.identity || request.limit < previous.limit))
			return std::unexpected(graph::Error::domain);
		Block<S> next{{}, request.identity, request.limit, 0, true, previous.initialized ? previous.limit : 0};
		if (previous.initialized)
		{
			next.lanes = previous.lanes;
			for (std::size_t i = 0; i < input.size(); ++i)
			{
				auto& lane = next.lanes[i];
				if (lane.id != input[i].id ||
				    (lane.value.stop == Stop::budget && (!lane.value.last || lane.value.index != previous.limit)))
					return std::unexpected(graph::Error::domain);
				const auto start = lane.value.transitions;
				detail::advance(lane.value, p, request.limit, map.step, inspect);
				next.transitions += lane.value.transitions - start;
			}
		}
		else
		{
			next.lanes.resize(input.size());
			std::vector<std::size_t> workspace(input.size());
			using Output = StridedSpan<Sample<Orbit<S>>>;
			auto out = Output::make(std::span{next.lanes}, input.size());
			if (!out || !trace_batch(input, *out, workspace, Schedule::compact, map, p, request.limit, inspect))
				return std::unexpected(graph::Error::shape);
			for (const auto& lane : next.lanes)
				next.transitions += lane.value.transitions;
		}
		return next;
	}

	template <class S, class O, class Delta>
	struct BlockPorts
	{
		graph::Port<Block<S>> state;
		graph::Port<O> observation;
		graph::Port<Delta> contribution;
	};

	/// Preparation, the sampled domain and the display transform can have independent upstream subgraphs.
	template <class S, class O, class Delta, class Prepared, class X, class Display, class Run, class Observe,
	          class Reduce>
	requires graph::OperationFor<Run, Block<S>, Prepared, Seeds<X>, Request, Block<S>> &&
	         graph::OperationFor<Observe, O, Block<S>, Display> && graph::OperationFor<Reduce, Delta, O>
	[[nodiscard]] auto record_block(graph::Recorder& recorder, graph::Port<Prepared> prepared,
	                                graph::Port<Seeds<X>> seeds, graph::Port<Request> request,
	                                graph::Port<Block<S>> previous, graph::Port<Display> display, Run run,
	                                Observe observe, Reduce reduce, std::uint64_t specialization = 0)
		-> BlockPorts<S, O, Delta>
	{
		auto checked = recorder.guard(request,
		                              [specialization](const Request& r)
		                              {
										  return r.specialization == specialization;
									  });
		auto state = recorder.apply<Block<S>>("orbit block", std::move(run), prepared, seeds, checked, previous);
		auto observation = recorder.apply<O>("observe block", std::move(observe), state, display);
		return {state, observation, recorder.apply<Delta>("block contribution", std::move(reduce), observation)};
	}
} // namespace almond::math::dynamics

namespace almond::math::graph
{
	template <class S>
	requires std::is_trivially_copyable_v<dynamics::Sample<dynamics::Orbit<S>>>
	struct CacheBytes<dynamics::Block<S>>
	{
		static auto measure(const dynamics::Block<S>& value) noexcept -> std::size_t
		{
			return internal::container_bytes(sizeof(value), value.lanes.capacity(),
			                                 sizeof(dynamics::Sample<dynamics::Orbit<S>>));
		}
	};
} // namespace almond::math::graph

namespace almond::math::dynamics
{
	/// The source owner changes revision on any update to content, shape, indexing or stride.
	template <class X>
	[[nodiscard]] auto bind_seeds(graph::Execution& run, graph::Port<Seeds<X>> input, Seeds<X> samples,
	                              std::optional<graph::Version> version = std::nullopt)
	{
		return run.set_borrowed(input, samples, version);
	}

	template <class S>
	[[nodiscard]] auto borrow_lanes(graph::Recorder& recorder, graph::Port<Block<S>> block)
	{
		using View = std::span<const Sample<Orbit<S>>>;
		return recorder.apply_borrowed<View>(
			"borrow lanes", 0,
			[](const Block<S>& value) -> View
			{
				return value.lanes;
			},
			block);
	}
} // namespace almond::math::dynamics
