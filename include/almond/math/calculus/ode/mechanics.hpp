#pragma once
namespace almond::math::calculus::ode
{
	template <class X, class V = X>
	struct Phase
	{
		X position;
		V velocity;
	};
	template <class X, class V, class T, class Field>
	auto symplectic_euler(Phase<X, V> p, T h, Field acceleration)
	{
		p.velocity = p.velocity + acceleration(p.position) * h;
		p.position = p.position + p.velocity * h;
		return p;
	}
	template <class X, class V, class T, class Field>
	auto verlet(Phase<X, V> p, T h, Field acceleration)
	{
		p.velocity = p.velocity + acceleration(p.position) * (h / 2);
		p.position = p.position + p.velocity * h;
		p.velocity = p.velocity + acceleration(p.position) * (h / 2);
		return p;
	}
} // namespace almond::math::calculus::ode
