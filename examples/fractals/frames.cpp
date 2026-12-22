#include <algorithm>
#include <chrono>
#include <iostream>

#include "almond/math/fractals/julibrot.hpp"
#include "almond/math/graph.hpp"

namespace
{
	using namespace almond::math;
	using Plane = geometry::RectangularFrame<double, 4, 2>;
	using UV = geometry::Point<double, void, 2>;
	using Cloud = std::vector<geometry::Point<double, void, 4>>;
	auto samples(unsigned side) -> Cloud
	{
		Cloud out;
		const auto initial = fractals::julibrot_plane<double>({-.25, 0.}, .25).value();
		for (unsigned j = 0; j < side; ++j)
			for (unsigned i = 0; i < side; ++i)
				out.push_back(
					initial.embed(UV{linalg::make_vec((2. * i + 1) / side - 1, (2. * j + 1) / side - 1)}).value());
		return out;
	}
	auto projected(const Cloud& cloud, double angle) -> double
	{
		const auto frame = fractals::julibrot_plane<double>({-.25, 0.}, angle).value();
		double total = 0;
		for (auto point : cloud)
		{
			const auto p = frame.project(point).value().coordinates.coordinates();
			total += p[0] * p[0] + p[1] * p[1];
		}
		return total;
	}
	auto section(const Cloud& cloud, double angle) -> double
	{
		const auto frame = fractals::julibrot_plane<double>({-.25, 0.}, angle).value();
		double total = 0;
		for (auto point : cloud)
		{
			const auto uv = frame.project(point).value().coordinates;
			total += fractals::julibrot(frame, uv).value().orbit(32).orbit.index;
		}
		return total;
	}
} // namespace
auto main() -> int
{
	graph::Recorder recording;
	const auto side = recording.input<unsigned>("side");
	const auto theta = recording.input<double>("angle");
	const auto points = recording.apply<Cloud>("cloud", samples, side);
	const auto project = recording.apply<double>("project", projected, points, theta);
	const auto sample = recording.apply<double>("section", section, points, theta);
	graph::Execution ctx(recording.finish().value());
	ctx.set_budget(1 << 20);
	if (!ctx.set(side, 64u) || !ctx.set(theta, 0.) || !ctx.evaluate(project) || !ctx.evaluate(sample))
		return 1;
	std::array<double, 31> times{}, fields{};
	double digest = 0;
	for (unsigned i = 0; i < times.size(); ++i)
	{
		if (!ctx.set(theta, .05 * (i + 1)))
			return 2;
		using Clock = std::chrono::steady_clock;
		using Us = std::chrono::duration<double, std::micro>;
		const auto start = Clock::now();
		digest += ctx.evaluate(project).value();
		const auto middle = Clock::now();
		digest += ctx.evaluate(sample).value();
		times[i] = Us(middle - start).count();
		fields[i] = Us(Clock::now() - middle).count();
	}
	std::ranges::sort(times);
	std::ranges::sort(fields);
	std::cout << "clouds=" << ctx.evaluations(points.node) << " projections=" << ctx.evaluations(project.node)
	          << " sections=" << ctx.evaluations(sample.node) << " project_us=" << times[15]
	          << " section_us=" << fields[15] << " digest=" << digest << '\n';
	return ctx.evaluations(points.node) == 1 && ctx.evaluations(project.node) == 32 &&
	               ctx.evaluations(sample.node) == 32 && std::isfinite(digest) ?
	           0 :
	           3;
}
