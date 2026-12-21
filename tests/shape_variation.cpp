#include "almond/math/calculus.hpp"
#include "almond/math/discrete/shape_energy.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool shape_variation()
	{
		using namespace discrete;
		cases::Mesh input(cases::square());
		auto& c = input.c;
		auto p = ShapeProblem::prepare(c, *edge_lengths(c, input.x)).value();
		auto e = p.pairs.front();
		auto q = p.initial;
		auto d = q;
		for (Id i = 0; i < 2; ++i)
		{
			auto v = basis_spin(i + 1);
			d[i] = v - q[i] * inner(q[i], v);
		}
		for (auto w : {Stiffness{1, 1, 1, 1}, Stiffness{1, .1, .7, .01}, Stiffness{1, 0, 1, .1}})
		{
			auto energy = frame_energy(p, q, w).value();
			auto f = [&](auto x, auto y)
			{
				using T = std::remove_cvref_t<decltype(x[0])>;
				auto left = [](Quaternion a, auto v)
				{
					decltype(v) r{};
					for (Id j = 0; j < 4; ++j)
					{
						auto col = (a * basis_spin(j)).coefficients();
						for (Id i = 0; i < 4; ++i)
							r[i] = r[i] + v[j] * T{col[i]};
					}
					return r;
				};
				auto a = left(e.transition, x), s = a + y, z = y - a;
				using std::sqrt;
				auto pairing = [](const auto& a, const auto& b)
				{
					T sum{};
					for (Id i = 0; i < 4; ++i)
						sum = sum + a[i] * b[i];
					return sum;
				};
				auto norm = sqrt(pairing(s, s));
				auto axis = basis_spin(1);
				std::array<Quaternion, 4> u{identity_spin(), e.z, axis, axis * e.z};
				T result{};
				for (Id k = 0; k < 4; ++k)
				{
					auto t = pairing(left(u[k], s), z) / norm;
					result = result + T{.5 * e.weight * w[k]} * t * t;
				}
				return result;
			};
			auto jvp = calculus::jvp(f, calculus::at(q[e.i].coefficients(), q[e.j].coefficients()),
			                         calculus::along(d[e.i].coefficients(), d[e.j].coefficients()));
			auto diff = [&](double h)
			{
				return frame_energy(p, Spinors{unit(q[0] + h * d[0]), unit(q[1] + h * d[1])}, w)->value;
			};
			double g = sp::dot(pack(energy.tangent), pack(d));
			if (std::abs(g - jvp.derivative) > 1e-10 || std::abs(g - (diff(1e-5) - diff(-1e-5)) / 2e-5) > 1e-7)
				return false;
			auto frozen = unpack(energy.frozen.apply(pack(q)).value());
			for (Id i = 0; i < 2; ++i)
				if (length(frozen[i] + energy.correction[i] - energy.gradient[i]) > 1e-10)
					return false;
			auto gauged = p;
			gauged.pairs[0].transition = -e.transition;
			auto changed = frame_energy(gauged, Spinors{-q[0], q[1]}, w).value();
			if (std::abs(changed.value - energy.value) > 1e-12 ||
			    length(changed.gradient[0] + energy.gradient[0]) > 1e-12 ||
			    length(changed.gradient[1] - energy.gradient[1]) > 1e-12)
				return false;
		}
		return true;
	}
} // namespace almond::math::tests
