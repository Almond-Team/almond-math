#pragma once

#include <array>
#include <stdexcept>
#include <string_view>

#include "almond/math/dynamics/graph.hpp"
#include "almond/math/fractals/julibrot.hpp"

namespace paired_orbit
{
	using namespace almond::math;
	using namespace almond::math::dynamics;
	using C = numbers::Complex<double>;
	struct Pair
	{
		C z, c;
	};
	using Tile = Block<Pair>;
	using Input = Seeds<double>;
	struct Model
	{
		double angle = .6, coefficient = -.125;
	};
	struct Style
	{
		double camera = 1, palette = 1;
	};
	using Pixels = std::array<double, 65>;
	enum class Mode
	{
		direct,
		off,
		tiny,
		hot,
		palette,
		camera,
		angle,
		coefficient,
		version,
		resume,
		cold,
		copy
	};
	inline constexpr std::array names{"direct", "off",         "tiny",    "hot",    "palette", "camera",
	                                  "angle",  "coefficient", "version", "resume", "cold",    "copy"};

	inline auto block(Model m, Input input, Request request, const Tile& prefix)
	{
		const auto frame = fractals::julibrot_plane(C{m.coefficient}, m.angle).value();
		const Recurrence map{
			[&](double u, int, StepIndex)
			{
				const auto p =
					fractals::julibrot(frame, geometry::Point<double, void, 2>{linalg::make_vec(u, 0.)}).value();
				return Pair{p.z, p.c};
			},
			[](Pair v, int, StepIndex)
			{
				return Pair{v.z * v.z + v.c, v.c};
			}};
		return compute_block(input, request, prefix, map, 0,
		                     [](Pair, StepIndex)
		                     {
								 return Criteria{};
							 });
	}
	inline auto paint(const Tile& tile, Style s) -> Pixels
	{
		Pixels out{};
		for (size_t i = 0; i < out.size(); ++i)
			out[i] = tile.lanes.at(i).value.last.value().z.real * s.camera + s.palette;
		return out;
	}
	inline auto reduce(const Pixels& values) -> double
	{
		double sum = 0;
		for (double v : values)
			sum += v;
		return sum;
	}
	struct Record
	{
		graph::Recorder recorder;
		graph::Port<Model> model = recorder.input<Model>("plane");
		graph::Port<Input> samples = recorder.input<Input>("seeds");
		graph::Port<Request> request = recorder.input<Request>("budget");
		graph::Port<Tile> prefix = recorder.input<Tile>("prefix");
		graph::Port<Style> style = recorder.input<Style>("style");
		BlockPorts<Pair, Pixels, double> ports =
			record_block<Pair, Pixels, double>(recorder, model, samples, request, prefix, style, block, paint, reduce);
	};
	struct Fixture
	{
		Mode mode;
		std::array<Sample<double>, 65> data{};
		Input input = Input::make(std::span<const Sample<double>>{data}, data.size()).value();
		Model model{};
		Style style{};
		Request request{{1, 1}, data.size(), 256};
		Record h;
		graph::Plan plan = h.recorder.finish().value();
		graph::Execution run{plan};
		const std::array<graph::NodeId, 2> targets{h.ports.state.node, h.ports.contribution.node};
		Tile prefix;
		graph::Statistics fresh_stats{};
		std::uint64_t revision = 1;
		void bind(graph::Execution& r)
		{
			r.set_budget(mode == Mode::off ? 0 : mode == Mode::tiny ? 1 : 65536);
			r.set(h.model, model).value();
			r.set_borrowed(h.samples, input, graph::Version{1, revision}).value();
			r.set(h.request, request).value();
			r.set(h.prefix, Tile{}).value();
			r.set(h.style, style).value();
		}
		explicit Fixture(Mode m) : mode(m)
		{
			for (size_t i = 0; i < data.size(); ++i)
				data[i] = {i, (double(i) - 32) / 256};
			if (mode == Mode::resume)
				prefix = block(model, input, Request{request.identity, data.size(), 64}, {}).value();
			if (mode != Mode::direct && mode != Mode::resume && mode != Mode::cold)
			{
				bind(run);
				run.run(targets).value();
			}
		}
		Fixture(const Fixture&) = delete;
		auto evaluate() -> double
		{
			const bool odd = ++revision % 2 != 0;
			switch (mode)
			{
				case Mode::direct:
				case Mode::resume:
					return reduce(paint(block(model, input, request, prefix).value(), style));
				case Mode::cold:
					{
						Record local;
						graph::Execution fresh{local.recorder.finish().value()};
						fresh.set_budget(65536);
						fresh.set(local.model, model).value();
						fresh.set_borrowed(local.samples, input, graph::Version{1, revision}).value();
						fresh.set(local.request, request).value();
						fresh.set(local.prefix, Tile{}).value();
						fresh.set(local.style, style).value();
						fresh.run(std::array{local.ports.state.node, local.ports.contribution.node}).value();
						fresh_stats = fresh.statistics();
						return fresh.read(local.ports.contribution).value();
					}
				case Mode::copy:
					return reduce(paint(run.read(h.ports.state).value(), style));
				case Mode::version:
					run.set_borrowed(h.samples, input, graph::Version{1, revision}).value();
					break;
				case Mode::angle:
				case Mode::coefficient:
					if (mode == Mode::angle)
						model.angle = odd ? .6 : .9;
					else
						model.coefficient = odd ? -.125 : -.25;
					run.set(h.model, model).value();
					break;
				case Mode::palette:
					style.palette = odd ? 1 : 2;
					run.set(h.style, style).value();
					break;
				case Mode::camera:
					style.camera = odd ? 1 : 2;
					run.set(h.style, style).value();
					break;
				default:
					break;
			}
			run.run(targets).value();
			return run.read(h.ports.contribution).value();
		}
		void check()
		{
			for (int k = 0; k < 2; ++k)
			{
				const auto before = run.evaluations(h.ports.state.node);
				auto value = evaluate();
				auto ref = block(model, input, request, {}).value();
				if (value != reduce(paint(ref, style)) || ref.transitions != 65 * 256)
					throw std::runtime_error("Julibrot scalar mismatch");
				if (mode == Mode::resume && block(model, input, request, prefix)->transitions != 65 * 192)
					throw std::runtime_error("Julibrot prefix mismatch");
				if (mode == Mode::direct || mode == Mode::cold || mode == Mode::resume)
					continue;
				const auto& actual = run.read_ref(h.ports.state).value().get();
				const bool rerun = mode == Mode::off || mode == Mode::tiny || mode == Mode::angle ||
				                   mode == Mode::coefficient || mode == Mode::version;
				if (run.evaluations(h.ports.state.node) != before + rerun || actual.lanes.size() != 65)
					throw std::runtime_error("Unexpected tile reuse");
				for (size_t i = 0; i < 65; ++i)
				{
					const auto& a = actual.lanes[i];
					if (a.id != i || a.value.index != 256 || a.value.last->z != ref.lanes[i].value.last->z ||
					    a.value.last->c != ref.lanes[i].value.last->c)
						throw std::runtime_error("Julibrot lane mismatch");
				}
			}
		}
	};
} // namespace paired_orbit
