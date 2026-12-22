#include <future>

#include "almond/math/dynamics/publication.hpp"
#include "cases.hpp"
#include "graph_fixture.hpp"

namespace almond::math::tests
{
	auto fractal_publication() -> bool
	{
		using namespace orbits;
		graph::Recorder recording;
		auto h = build(recording);
		const auto abort = recording.input<bool>("cancel reduction");
		h.ports.contribution = recording.apply<double>(
			"optional failure",
			[](double v, bool cancel) -> std::expected<double, graph::Error>
			{
				if (cancel)
					return std::unexpected(graph::Error::domain);
				return v;
			},
			h.ports.contribution, abort);
		const auto plan = recording.finish().value();
		const std::array<Sample<C>, 2> data{{{1, C{}}, {2, C{1.}}}};
		const auto seeds = Seeds<C>::make(std::span{data}, 2).value();
		graph::Execution first(plan);
		first.set_budget(4096);
		if (!bind_tile(first, h, seeds, 3) || !first.set(abort, false))
			return false;
		constexpr Interval a{11, 8, 0, 3}, b{11, 8, 3, 7};
		auto packet = publish(first, h.ports, a);
		std::optional<Publication<C, double>> accepted;
		if (!packet || !deliver(accepted, a, *packet) || deliver(accepted, a, *packet) ||
		    !first.read_ref(h.ports.state))
			return false;
		first.set_budget(1);
		if (!first.statistics().evictions || !first.set(h.request, Request{{1, 1}, 2, 7}) ||
		    first.read_ref(h.ports.state))
			return false;
		auto other = std::async(std::launch::async,
		                        [&]() -> std::optional<Publication<C, double>>
		                        {
									graph::Execution second(plan);
									if (!bind_tile(second, h, seeds, 7) || !second.set(abort, false) ||
									    !second.set(h.prefix, packet->state))
										return {};
									const auto result = publish(second, h.ports, b);
									if (!result)
										return {};
									return *result;
								});
		if (!first.set(h.prefix, accepted->state) || !first.set(abort, true) || publish(first, h.ports, b) ||
		    first.read_ref(h.ports.state) || accepted->state.limit != 3 || !first.set(abort, false))
			return false;
		auto retry = publish(first, h.ports, b);
		const auto independent = other.get();
		const auto direct = julia(C{-1.}, seeds, {{1, 1}, 2, 7}, {});
		if (!retry || !independent || !direct || retry->state.transitions != 8 || !first.statistics().bypasses ||
		    retry->contribution != independent->contribution || retry->contribution != sum(project(*direct, 2.)) ||
		    retry->state.lanes.data() == independent->state.lanes.data())
			return false;
		return deliver(accepted, b, *retry) && !deliver(accepted, b, *independent) && !deliver(accepted, b, *packet) &&
		       accepted->state.limit == 7 && packet->state.limit == 3;
	}
} // namespace almond::math::tests
