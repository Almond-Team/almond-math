#pragma once
#include "almond/math/discrete/whitney.hpp"
namespace almond::math::discrete
{
	using Degrees = std::array<sp::Vector, 4>;
	struct Decomposition
	{
		sp::Vector exact, coexact, harmonic, periods;
		double reconstruction{}, closed{}, coclosed{}, orthogonality{};
		Id harmonic_dimension{};
	};
	class Hodge
	{
		Revision revision_{};
		Id dimension_{};
		std::array<sp::Matrix, 4> mass_, d_;
		std::array<sp::Plan, 4> factors_;
		std::array<std::vector<bool>, 4> excluded_;
		bool admissible(Id k, sp::Input x) const;

	public:
		static sp::Result<Hodge> prepare(const Complex&, Positions, const Relative& rel = {});
		const auto& mass(Id k) const
		{
			return mass_.at(k);
		}
		const auto& derivative(Id k) const
		{
			return d_.at(k);
		}
		sp::Result<sp::Vector> delta(Id k, sp::Input) const;
		sp::Result<Degrees> dirac(const Degrees&) const;
		sp::Result<sp::Vector> laplacian(Id k, sp::Input) const;
		sp::Result<Decomposition> decompose(const Complex&, Id k, sp::Input,
		                                    std::span<const topology::Chain> periods = {}, double tol = 1e-11) const;
	};
} // namespace almond::math::discrete
