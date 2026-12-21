#pragma once
#include "almond/math/linalg/sparse/solve.hpp"
namespace almond::math::linalg::sparse
{
	using Basis = std::vector<Vector>;
	struct SpectralOptions
	{
		Index count = 1, extra = 6, iterations = 200;
		double shift = 1e-4, tolerance = 1e-10, cluster = 1e-7;
	};
	struct Spectrum
	{
		Vector values, residuals;
		Basis modes;
		std::vector<Index> boundaries;
		Index iterations{}, solves{};
		bool cuts_cluster{};
		Matrix mass;
		double cluster_tolerance{};
		bool right_confirmed{};
		Result<Vector> project(Input x, Index begin, Index end) const;
		Result<Vector> coefficients(Input x) const;
		Result<Vector> reconstruct(Input weights) const;
	};
	/// Block inverse iteration with Rayleigh-Ritz extraction in the mass inner product.
	Result<Spectrum> spectrum(const Matrix& stiffness, const Matrix& mass, SpectralOptions options = {});
	namespace ritz
	{
		struct Rotation
		{
			Vector values;
			Basis columns;
		};
		Result<Rotation> symmetric(Basis rows, double tolerance);
	} // namespace ritz
} // namespace almond::math::linalg::sparse
