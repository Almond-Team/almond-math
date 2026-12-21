#pragma once
#include "almond/math/topology/complex.hpp"
namespace almond::math::topology
{
	using Chain = std::vector<std::int64_t>;
	class Relative
	{
		Revision version_{};
		std::array<std::vector<bool>, 4> mask_;

	public:
		using Selection = std::array<std::vector<Id>, 4>;
		static Result<Relative> quotient(const Complex&, const Selection&);
		static Result<Relative> boundary(const Complex&);
		bool compatible(const Complex& c) const
		{
			return !version_ || version_ == c.revision();
		}
		bool excluded(Id k, Id i) const
		{
			return version_ && mask_.at(k).at(i);
		}
	};
	/// Full ID vectors, with zeros on the relative subcomplex.
	Result<Chain> boundary(const Complex&, Id degree, std::span<const std::int64_t>, const Relative& relative = {});
	Result<Chain> coboundary(const Complex&, Id degree, std::span<const std::int64_t>, const Relative& relative = {});
	enum class Field
	{
		real,
		mod2
	};
	using Cycle = std::vector<double>;
	struct Homology
	{
		Field field;
		double tolerance;
		std::array<Id, 4> ranks{}, betti{};
		std::array<std::vector<Cycle>, 4> representatives;
		std::ptrdiff_t euler{};
	};
	Result<Homology> homology(const Complex&, Field, double tolerance, const Relative& relative = {});
	struct Generators
	{
		std::vector<Id> tree, cotree, generators;
		std::vector<Chain> cycles, dual_cycles;
		std::vector<Chain> intersections;
	};
	/// With relative=true the primal paths can end on the boundary and dual cycles are closed.
	Result<Generators> tree_cotree(const Complex&, bool relative = false);
} // namespace almond::math::topology
