#pragma once

#include <expected>
#include <functional>
#include <span>
#include <vector>

#include "almond/math/probability/measure.hpp"

namespace almond::math::probability
{
	template <Measure M, std::floating_point T = double>
	struct MixedWeight
	{
		Mass<T> atom;
		Density<M, T> continuous;
	};

	/// Atoms have unconditional probabilities. The caller supplies the normalized conditional density at x.
	template <class Value, Measure M, std::floating_point T = double>
	class MixedLaw
	{
	public:
		using Atom = Sample<Value, Measure::counting, T>;
		[[nodiscard]] static auto make(Support domain, std::span<const Atom> atoms)
			-> std::expected<MixedLaw, WeightStatus>
		{
			auto sum = Mass<T>::make(domain, 0);
			for (const auto& atom : atoms)
			{
				sum = combine(sum, atom.weight);
				if (!sum.valid())
					return std::unexpected(sum.status());
			}
			return MixedLaw{domain, T{1} - sum.value(), atoms};
		}
		[[nodiscard]] auto continuous_mass() const noexcept -> Mass<T>
		{
			return Mass<T>::make(domain_, residual_);
		}

		template <class Equal = std::equal_to<>>
		[[nodiscard]] auto evaluate(const Value& x, Density<M, T> conditional, Equal equal = {}) const
			-> MixedWeight<M, T>
		{
			using D = Density<M, T>;
			auto mass = Mass<T>::outside(domain_);
			for (const auto& atom : atoms_)
				if (equal(atom.value, x))
					mass = combine(mass, atom.weight);
			if (conditional.support() != domain_)
				return {mass, D::failure(domain_, WeightStatus::incompatible)};
			if (conditional.status() != WeightStatus::inside)
				return {mass, conditional};
			return {mass, D::make(domain_, residual_ * conditional.value())};
		}

	private:
		MixedLaw(Support domain, T residual, std::span<const Atom> atoms)
			: domain_(domain), residual_(residual), atoms_(atoms.begin(), atoms.end())
		{}
		Support domain_;
		T residual_;
		std::vector<Atom> atoms_;
	};
} // namespace almond::math::probability
