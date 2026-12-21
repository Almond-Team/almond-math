#pragma once

#include <span>

#include "almond/math/probability/measure.hpp"

namespace almond::math::probability
{
	template <Measure To, Measure From, std::floating_point T>
	[[nodiscard]] auto change_measure(Density<From, T> source, Support target, T jacobian) noexcept -> Density<To, T>
	{
		using D = Density<To, T>;
		if (!source.valid())
			return D::failure(target, source.status());
		if (source.status() == WeightStatus::outside)
			return D::outside(target);
		if (!std::isfinite(jacobian))
			return D::failure(target, WeightStatus::invalid);
		if (jacobian == 0)
			return D::failure(target, WeightStatus::singular);
		const auto value = source.value() / std::abs(jacobian);
		if (!std::isfinite(value))
			return D::failure(target, WeightStatus::overflow);
		return D::make(target, value);
	}

	template <std::floating_point T = double>
	struct AreaHit
	{
		Density<Measure::area, T> density;
		T distance;
		T cosine; // dot(unit normal, -unit ray)
	};

	template <std::floating_point T>
	[[nodiscard]] auto area_to_solid_angle(AreaHit<T> hit, Support target) noexcept -> Density<Measure::solid_angle, T>
	{
		using D = Density<Measure::solid_angle, T>;
		if (!hit.density.valid())
			return D::failure(target, hit.density.status());
		if (hit.density.status() == WeightStatus::outside)
			return D::outside(target);
		if (!std::isfinite(hit.distance) || hit.distance < 0 || !(std::abs(hit.cosine) <= 1))
			return D::failure(target, WeightStatus::invalid);
		if (hit.distance == 0 || hit.cosine == 0)
			return D::failure(target, WeightStatus::singular);
		const auto jacobian = hit.cosine / hit.distance / hit.distance;
		if (jacobian == 0)
			return D::failure(target, WeightStatus::overflow);
		return change_measure<Measure::solid_angle>(hit.density, target, jacobian);
	}

	enum class Visibility
	{
		all,
		nearest
	};

	template <std::floating_point T>
	[[nodiscard]] auto project_area(std::span<const AreaHit<T>> hits, Support source, Support target,
	                                Visibility visibility) noexcept -> Density<Measure::solid_angle, T>
	{
		using D = Density<Measure::solid_angle, T>;
		auto result = D::outside(target);
		const AreaHit<T>* nearest = nullptr;
		for (const auto& hit : hits)
		{
			if (hit.density.support() != source)
				return D::failure(target, WeightStatus::incompatible);
			if (!hit.density.valid())
				return D::failure(target, hit.density.status());
			if (!std::isfinite(hit.distance) || hit.distance < 0)
				return D::failure(target, WeightStatus::invalid);
			if (visibility == Visibility::all)
				result = combine(result, area_to_solid_angle(hit, target));
			else if (!nearest || hit.distance < nearest->distance)
				nearest = &hit;
		}
		return nearest ? area_to_solid_angle(*nearest, target) : result;
	}
} // namespace almond::math::probability
