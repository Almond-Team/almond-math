#include <algorithm>
#include <array>
#include <complex>
#include <cstring>

#include "almond/math/fractals/basins.hpp"
#include "almond/math/fractals/differential.hpp"
#include "almond/math/gpu/fractal_formula.hpp"
#include "almond/math/gpu/fractals.hpp"
#include "fractal_cases.hpp"

namespace gpu_tests
{
	namespace
	{
		namespace abi = almond::math::gpu::fractals;
		using Z = std::complex<double>;
		using C = almond::math::numbers::Complex<float>;
		auto reference(abi::Map family, double h) -> Z
		{
			const auto z = Z{.5, -.25} + h * Z{.125, .25}, previous = Z{.125, .5} + h * Z{.5, .25};
			const auto c = Z{.125, -.125} + h * Z{-.5, .125}, w = Z{.5, .125}, pole = Z{-.25, .25};
			const auto square = z * z;
			using enum abi::Map;
			switch (family)
			{
				case multibrot:
				case multijulia:
					return square * z + c;
				case tricorn:
					return std::conj(square) + c;
				case multicorn:
					return std::conj(square * z) + c;
				case burning_ship:
					return std::pow(Z{std::abs(z.real()), std::abs(z.imag())}, 2) + c;
				case phoenix:
					return square + c + w * previous;
				case rational:
					return square + c + w / (z - pole);
				case magnet:
					return std::pow((square + c - 1.) / (2. * z + c - 2.), 2);
				case sine:
					return std::sin(z) + c;
				case cosine:
					return std::cos(z) + c;
				case exponential:
					return std::exp(z) + c;
				case newton:
					return z - (square - 1.) / (2. * z);
				case halley:
					return z - 4. * z * (square - 1.) / (6. * square + 2.);
				case nova:
					return z - w * (square - 1.) / (2. * z) + c;
				case cubic:
					return square * z - 3. * z + c;
				default:
					return square + c;
			}
		}
		auto cpu_step(const abi::Input& input) -> C
		{
			using namespace almond::math;
			using namespace fractals;
			const auto m = static_cast<unsigned>(input.map);
			const auto pair = [](abi::Pair p)
			{
				return C{p.real, p.imaginary};
			};
			const auto z = pair(input.z), c = pair(input.c), w = pair(input.weight);
			if (m < 7 || m == 13)
				return PowerStep{}(z, Power<float>{m == 13 ? PowerMap::julia : static_cast<PowerMap>(m), c, 3}, 0)
				    .value();
			if (m <= 12)
				return complex_step(Memory<float>{z, pair(input.previous)},
				                    Formula<float>{static_cast<ComplexMap>(m - 7), c, w, pair(input.pole)})
				    ->z;
			if (m == 17)
				return z * z * z - 3.f * z + c;
			const std::array coefficients{C{-1}, C{}, C{1}};
			const auto poly = polynomial::PolynomialView<C>::make(coefficients, 3).value();
			BasinOptions<float> options{static_cast<Method>(m - 14)};
			options.shift = c;
			options.relaxation = w;
			return classify_basin<float>(poly, z, 1, options).last.value();
		}
	} // namespace
	void fractal_local(Suite& suite, const std::string& kind)
	{
		constexpr unsigned count = 18;
		std::array<abi::Input, count> records{};
		for (unsigned i = 0; i < count; ++i)
			records[i] = {static_cast<abi::Map>(i),
			              700 + i,
			              3,
			              7,
			              {.5f, -.25f},
			              {.125f, .5f},
			              {.125f, -.125f},
			              {.5f, .125f},
			              {-.25f, .25f},
			              {.125f, .25f},
			              {.5f, .25f},
			              {-.5f, .125f},
			              8.f,
			              1e-6f};
		const auto path = "precise-column/" + kind + "/fractal_local.spv";
		Words input(sizeof(records) / 4);
		std::memcpy(input.data(), records.data(), sizeof(records));
		std::cout << "fractal\t" << path << '\t' << count << '\n';
		auto out = suite.run({suite.root / path}, input, 32 * count, count);
		for (unsigned i = 0; i < count; ++i)
		{
			abi::State s{};
			std::memcpy(&s, out.data() + 32 * i, sizeof(s));
			const auto& p = records[i];
			const auto z = reference(p.map, 0.);
			const auto derivative = (reference(p.map, 1e-5) - reference(p.map, -1e-5)) / 2e-5;
			const auto cpu = cpu_step(p);
			const auto test =
				[&](std::string name, double cpu_value, double value, double expected, Rule rule = Rule::numeric)
			{
				suite.check({"fractal-local-" + name, kind, rule}, i, cpu_value, value, expected);
			};
			test("id", p.id, s.id, 700 + i, Rule::bits);
			test("version", abi::version, s.version_tag, 1, Rule::bits);
			test("status", 0, static_cast<unsigned>(s.status), 0, Rule::category);
			test("index", 1, s.index, 1, Rule::category);
			test("derivative", 0, s.derivative_status, 0, Rule::category);
			test("x", cpu.real, s.z.real, z.real());
			test("y", cpu.imaginary, s.z.imaginary, z.imag());
			test("px", p.z.real, s.previous.real, .5);
			test("py", p.z.imaginary, s.previous.imaginary, -.25);
			auto cpu_direction = derivative;
			if (i < 14)
			{
				using namespace almond::math::fractals;
				auto pair = [](abi::Pair a)
				{
					return C{a.real, a.imaginary};
				};
				Operation<float> operation =
					i < 7 || i == 13 ? Operation<float>{Power<float>{
										   i == 13 ? PowerMap::julia : static_cast<PowerMap>(i), pair(p.c), 3}} :
									   Operation<float>{Formula<float>{static_cast<ComplexMap>(i - 7), pair(p.c),
									                                   pair(p.weight), pair(p.pole)}};
				auto tangent = variation<float>(operation, {pair(p.z), pair(p.previous)},
				                                {pair(p.dz), pair(p.dprevious)}, pair(p.dc))
				                   .tangent.value()
				                   .z;
				cpu_direction = {tangent.real, tangent.imaginary};
			}
			test("dx", cpu_direction.real(), s.dz.real, derivative.real());
			test("dy", cpu_direction.imag(), s.dz.imaginary, derivative.imag());
			const auto initial = std::hypot(.75, .5), last = std::abs(z - Z{-.25, .25});
			const auto d = std::hypot(cpu.real + .25, cpu.imaginary - .25);
			test("min", std::min(d, initial), s.minimum, std::min(initial, last));
			test("max", std::max(d, initial), s.maximum, std::max(initial, last));
		}
		require(!abi::bind_formula(abi::Recurrence::custom, 0, {}, {}), "unsupported custom formula");
		std::array<abi::Input, 6> edits{};
		for (unsigned i = 0; i < 6; ++i)
			edits[i] = abi::bind_formula(abi::Recurrence(i % 3), i, {.5f, .25f}, {.125f, -.25f}, {.5f, 0},
			                             {i < 3 ? .35f : -.25f, 0})
			               .value();
		Words values(6 * 32);
		std::memcpy(values.data(), edits.data(), sizeof(edits));
		std::cout << "fractal\t" << path << "\t6\tedit\n";
		auto actual = suite.run({suite.root / path}, values, 6 * 32, 6);
		for (unsigned i = 0; i < 6; ++i)
		{
			abi::State s;
			std::memcpy(&s, actual.data() + 32 * i, sizeof(s));
			auto cpu = cpu_step(edits[i]);
			Z z{.5, i % 3 == 1 ? -.25 : .25};
			auto expected = z * z + Z{.125, -.25} + (i % 3 == 2 ? (i < 3 ? .175 : -.125) : 0.);
			suite.check({"fractal-edit-x", kind}, i, cpu.real, s.z.real, expected.real());
			suite.check({"fractal-edit-y", kind}, i, cpu.imaginary, s.z.imaginary, expected.imag());
		}
	}
} // namespace gpu_tests
