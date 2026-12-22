#pragma once

#include <cstdlib>
#include <cstring>
#include <vector>

#include "almond/math/fractals/julibrot.hpp"
#include "almond/math/gpu/fractals.hpp"
#include "window.hpp"

namespace demo
{
	namespace api = almond::math::gpu::fractals;
	namespace maps = almond::math::fractals;
	using C = almond::math::numbers::Complex<float>;
	struct Planes
	{
		float x = -.785f, y = .14f, angle = 90, scale = 1;
		unsigned limit = 64, family = 0;
		bool gpu = false;
		friend bool operator==(const Planes&, const Planes&) = default;
	};
	constexpr std::array names{"Julibrot",  "Julia",        "Multibrot",  "MultiJulia",     "Tricorn",
	                           "Multicorn", "Burning Ship", "Phoenix",    "Rational Julia", "Magnet",
	                           "Sine",      "Cosine",       "Exponential"};
	inline auto pair(C z) -> api::Pair
	{
		return {z.real, z.imaginary};
	}
	inline auto complex(api::Pair z) -> C
	{
		return {z.real, z.imaginary};
	}

	struct Coordinates
	{
		Planes params;
		almond::math::geometry::RectangularFrame<float, 4, 2> frame;
		explicit Coordinates(Planes p)
			: params(p),
			  frame(maps::julibrot_plane<float>({p.x, p.y}, (p.angle / 90.f) * (std::numbers::pi_v<float> / 2)).value())
		{}
		/// u and v range over the combined view. The left plane selects c for the right plane.
		auto operator()(float u, float v, unsigned id = 0) const -> api::Input
		{
			using namespace almond::math;
			const auto m = u < .5f ? 0u : params.family;
			C uv{((u < .5f ? u : u - .5f) * 2 - .5f) * 3.6f * params.scale, (.5f - v) * 3.6f * params.scale};
			api::Input in{};
			in.map = static_cast<api::Map>(m);
			in.degree = 3;
			in.id = id;
			in.channels = ~0u;
			in.weight = {m == 7 ? -.4f : .06f, 0};
			in.threshold = 8;
			in.tolerance = 1e-6f;
			in.pole = {.25f, .125f};
			if (u < .5f || m == 2 || m == 4 || m == 5 || m == 6)
			{
				in.c = {uv.real - .5f, uv.imaginary};
				in.dc = {1, 0};
			}
			else if (m == 0)
			{
				auto p = maps::julibrot(frame, geometry::Point<float, void, 2>{linalg::make_vec(uv.real, uv.imaginary)},
				                        geometry::Displacement<float, void, 2>{linalg::make_vec(1.f, 0.f)})
				             .value();
				in.map = p.parameter_plane ? api::Map::mandelbrot : api::Map::julia;
				in.z = pair(p.z);
				in.c = pair(p.c);
				in.dz = pair(p.dz);
				in.dc = pair(p.dc);
			}
			else
			{
				in.z = pair(uv);
				in.dz = {1, 0};
				in.c = {params.x, params.y};
			}
			return in;
		}
	};
	struct Sample
	{
		unsigned steps{};
		api::Status status{};
		float trap{}, derivative{};
		unsigned derivative_status{};
		friend bool operator==(const Sample&, const Sample&) = default;
	};
	inline auto evaluate(api::Input p, unsigned limit, std::vector<C>* history = nullptr) -> Sample
	{
		using namespace almond::math;
		using namespace maps;
		const auto m = unsigned(p.map);
		auto z = Memory<float>{complex(p.z), complex(p.previous)},
			 tangent = Memory<float>{complex(p.dz), complex(p.dprevious)};
		const Power<float> power{static_cast<PowerMap>(m), complex(p.c), int(p.degree)};
		const Operation<float> op = m <= 6 ?
		                                Operation<float>{power} :
		                                Operation<float>{Formula<float>{static_cast<ComplexMap>(m - 7), complex(p.c),
		                                                                complex(p.weight), complex(p.pole)}};
		const auto radius = m <= 6 ? power.escape().radius : p.threshold;
		Sample out;
		out.trap = std::numeric_limits<float>::max();
		for (;;)
		{
			if (history)
				history->push_back(z.z);
			const auto d = z.z - complex(p.pole);
			out.trap = std::min(out.trap, std::hypot(d.real, d.imaginary));
			if (std::hypot(z.z.real, z.z.imaginary) > radius)
			{
				out.status = api::Status::escaped;
				break;
			}
			if (out.steps == limit)
				break;
			const auto next = variation(op, z, tangent, complex(p.dc));
			++out.steps;
			if (!next.value)
			{
				out.status =
					next.value.error() == dynamics::Fault::singular ? api::Status::singular : api::Status::nonfinite;
				break;
			}
			z = *next.value;
			if (!out.derivative_status)
			{
				if (next.tangent)
					tangent = *next.tangent;
				else
				{
					tangent = {};
					out.derivative_status = next.tangent.error() == DifferentialError::nonsmooth ? 1u : 3u;
				}
			}
		}
		out.derivative = std::hypot(tangent.z.real, tangent.z.imaginary);
		return out;
	}
	inline auto device_samples(Window& window, std::span<const api::Input> args, unsigned limit) -> std::vector<Sample>
	{
		const auto* path = std::getenv("ALMOND_SHADERS");
		if (!path)
			throw std::runtime_error("Set ALMOND_SHADERS to the compiled Slang directory");
		auto n = static_cast<unsigned>(args.size());
		const auto plan = api::prepare({n, limit, limit}).value();
		std::vector<std::byte> input(plan.input_bytes), output(plan.output_bytes);
		std::memcpy(input.data(), &plan.header, sizeof(plan.header));
		std::memcpy(input.data() + sizeof(plan.header), args.data(), args.size_bytes());
		// Whole orbits never write the active list or density. This pass only consumes the header and seeds.
		const auto pass = plan.passes[1];
		window.compute(std::filesystem::path(path) / "fractal_orbit.spv", input, output, pass.groups,
		               unsigned(pass.phase));
		std::vector<Sample> values(n);
		for (unsigned j = 0; j < n; ++j)
		{
			api::State s;
			std::memcpy(&s, output.data() + j * sizeof(s), sizeof(s));
			if (s.id != args[j].id || s.version_tag != api::version)
				throw std::runtime_error("GPU state mismatch");
			values[j] = {s.index, s.status, s.minimum, std::hypot(s.dz.real, s.dz.imaginary), s.derivative_status};
		}
		return values;
	}
} // namespace demo
