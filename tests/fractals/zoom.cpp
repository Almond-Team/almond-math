#include <iostream>

#include "almond/math/fractals/perturbation.hpp"
#include "almond/math/interop/zoom.hpp"
#include "almond/math/interop/zoom_graph.hpp"
#include "almond/math/interop/zoom_refine.hpp"

using namespace almond::math;
using namespace fractals::zoom;
using F = Scalar<160>;
using C = Pair<160>;
auto main() -> int
try
{
	auto v = View<160>::parse("-2", "0",
	                          "0.00000000000000000000000082718061255302767487140869206996285356581211090087890625");
	if (!v || v->scale != ldexp(F(1), -80) || View<160>::parse("0", "0", "1", 161))
		return 1;
	Seed<160> a{{}, v->center}, b{{}, v->center - C{v->scale}};
	auto p = direct(a, 4), q = direct(b, 4);
	if (!p || p->escaped || p->history.size() != 5 || !q || !q->escaped || q->history.size() != 2 ||
	    direct(a, 4, sizeof(C) * 4))
		return 2;
	auto recorded = graph::record(fractals::zoom::record<160>).value();
	graph::Execution run(recorded.plan);
	run.set_budget(65536);
	auto h = recorded.ports;
	if (!run.set(h.seed, a) || !run.set(h.prefix, {}) || !run.set(h.budget, {4}) || !run.set(h.angle, F(0)))
		return 3;
	if (!run.run(std::array{h.reference.node, h.variation.node}))
		return 8;
	auto first = run.read(h.variation).value();
	auto prefix = run.read(h.reference).value();
	if (!run.set(h.angle, F(.5)) || first == run.evaluate(h.variation).value() ||
	    run.evaluations(h.reference.node) != 1 || run.evaluations(h.variation.node) != 2)
		return 4;
	if (!run.set(h.prefix, prefix) || !run.set(h.budget, {12}))
		return 5;
	auto longer = run.evaluate(h.reference).value();
	if (longer.history.size() != 13 || !std::ranges::equal(prefix.history, std::span(longer.history).first(5)))
		return 6;
	if (!run.set(h.seed, b) || run.evaluate(h.reference).value().history != q->history)
		return 7;
	using D = Delta<double>;
	if (correction(D{}, D{.5}, D{.25}) != D{.5})
		return 9;
	Seed<160> center{C{F(.125)}, C{F(-.5), F(.125)}};
	auto ref = direct(center, 12).value();
	std::vector<D> table;
	for (auto z : ref.history)
		table.emplace_back(double(z.real), double(z.imaginary));
	for (auto [dz, dc] : std::array{std::pair{.003, 0.}, std::pair{0., .002}, std::pair{.004, -.003}})
	{
		auto high = direct(Seed<160>{center.z + C{F(dz)}, center.c + C{F(dc)}}, 12).value();
		size_t visits = 0;
		bool ok = true;
		auto trial =
			perturb<double>(92, table, D{dz}, D{dc}, 12,
			                [&](size_t i, D x)
			                {
								auto& z = high.history.at(i);
								ok &= std::hypot(double(z.real) - x.real, double(z.imaginary) - x.imaginary) < 1e-13;
								++visits;
							});
		if (!ok || visits != 13 || trial.status != Decision::budget)
			return 10;
	}
	auto other = direct(Seed<160>{{}, C{F(-.25)}}, 12).value();
	auto target = center;
	target.c.real += F(.002);
	auto transferred = refine(71, target, 12, ref, 0, &other, 5);
	auto high = direct(target, 12).value();
	if (!transferred.transferred || transferred.replayed || transferred.history.size() != 13 ||
	    transferred.status != Decision::budget)
		return 11;
	F trap = 1;
	for (size_t i = 0; i < 13; ++i)
	{
		if (norm_squared(transferred.history[i] - high.history[i]) > F(1e-24))
			return 12;
		trap = std::min(trap, sqrt(norm_squared(high.history[i])));
	}
	if (abs(trap - transferred.trap) > 1e-12)
		return 13;
	auto lost = refine(17, b, 4, *p, 0), fixed = refine(17, b, 4, *p, 5 * sizeof(C));
	auto tiny = Seed<160>{C{ldexp(F(1), -1100)}, v->center};
	if (lost.status != Decision::uncertain || lost.id != 17 || !lost.history.empty() || !fixed.replayed ||
	    fixed.history != q->history || fixed.status != Decision::escaped ||
	    refine(316, tiny, 4, *p, 0).status != Decision::uncertain)
		return 14;
	auto cancellation = refine(29, Seed<160>{{}, center.c}, 12, ref, 0);
	if (cancellation.status != Decision::uncertain)
		return 15;
	using Wide = Scalar<320>;
	auto highCenter = Seed<320>{{}, Pair<320>{Wide(-2)}};
	auto highNeighbor = highCenter;
	highNeighbor.c.real -= ldexp(Wide(1), -80);
	auto highA = direct(highCenter, 4), highB = direct(highNeighbor, 4);
	if (!highA || !highB || highA->escaped != p->escaped || highB->escaped != q->escaped ||
	    highB->history.size() != q->history.size())
		return 16;
	std::cout << "160-bit boundary OK\n";
}
catch (const std::exception& e)
{
	std::cerr << e.what() << '\n';
	return 100;
}
