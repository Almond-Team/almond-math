#pragma once
#include "almond/math/discrete/cage.hpp"
namespace almond::math::discrete
{
	struct Source
	{
		Id degree, id;
		std::array<double, 3> barycentric;
		double weight;
		static Source vertex(Id i, double w = 1)
		{
			return {0, i, {1, 0, 0}, w};
		}
		static Source face(Id i, std::array<double, 3> b, double w = 1)
		{
			return {2, i, b, w};
		}
		static Source located(const Location& p, double w = 1)
		{
			return face(p.cell, {p.weights[0], p.weights[1], p.weights[2]}, w);
		}
		Id vertex_id(const Complex& c, Id i) const
		{
			return degree ? c.face(id)[i] : id;
		}
		double sample(const Complex& c, sp::Input values) const;
	};
	sp::Result<sp::Vector> weak_load(const Complex&, std::span<const Source>);
	sp::Result<sp::Vector> density(const sp::Matrix& mass, sp::Input load);
	struct Flux
	{
		Id edge;
		double outward;
	};
	sp::Result<sp::Vector> neumann_load(const Complex&, Positions, std::span<const Flux>);
	enum class Gauge
	{
		anchor,
		mass_mean
	};
	enum class Compatibility
	{
		reject,
		project
	};
	struct Potential
	{
		sp::Solution solution;
		sp::Vector correction;
	};
	struct Incompatible
	{
		sp::Error error;
		std::vector<Id> components;
	};
	class Poisson
	{
		sp::Plan plan_;
		std::vector<Id> components_, anchors_;
		std::vector<bool> fixed_;
		sp::Vector mass_, totals_;
		Revision revision_{};
		Id prescribed_{};
		Gauge gauge_{};

	public:
		static sp::Result<Poisson> prepare(const Complex&, const sp::Matrix& stiffness, sp::Input mass,
		                                   std::span<const Id> dirichlet = {}, Gauge gauge = Gauge::mass_mean,
		                                   std::span<const Id> anchors = {});
		std::expected<Potential, Incompatible> solve(const Complex&, sp::Input load, sp::Input values = {},
		                                             Compatibility = Compatibility::reject) const;
		auto counters() const
		{
			return plan_.counters();
		}
	};
} // namespace almond::math::discrete
