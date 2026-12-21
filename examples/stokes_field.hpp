#pragma once
#include "almond/math/polarization/mueller.hpp"
#include "almond/math/spectral/psh/basis.hpp"
namespace almond::math::examples
{
	/// Band-limited incident field. The polarizer moves with the receiving frame.
	inline auto analyzer_intensity(const psh::Coefficients<3>& sky, const polarization::Frame<>& receiver)
		-> std::expected<double, NumericError>
	{
		auto basis = psh::Basis<3>::make(receiver);
		if (!basis)
			return std::unexpected(basis.error());
		auto light = basis->evaluate(sky);
		if (!light)
			return std::unexpected(light.error());
		const auto analysis = polarization::polarizer(receiver).apply(*light);
		if (!analysis)
			return std::unexpected(analysis.error());
		return analysis->i;
	}
} // namespace almond::math::examples
