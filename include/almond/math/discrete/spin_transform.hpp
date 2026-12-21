#pragma once
#include "almond/math/discrete/spin_structure.hpp"
#include "almond/math/linalg/sparse/spectrum.hpp"
namespace almond::math::discrete
{
	inline Quaternion pure(Vec v)
	{
		return Quaternion{0, v};
	}
	inline Quaternion identity_spin()
	{
		return {1, 0, 0, 0};
	}
	inline Quaternion basis_spin(Id k)
	{
		linalg::Vec4<double> e;
		e[k] = 1;
		return Quaternion{e};
	}
	sp::Vector pack(std::span<const Quaternion> q);
	Spinors unpack(sp::Input x);
	struct SurfaceDirac
	{
		Revision topology{}, metric{};
		sp::Matrix d, b, vertex_mass, face_mass;
		static SpinResult<SurfaceDirac> prepare(const Complex&, const Metric&, Positions);
		sp::Result<sp::Matrix> adjoint(const sp::Matrix& x) const;
		SpinResult<sp::Vector> density_change(std::span<const Quaternion> mu) const;
	};
	struct TangentCondition
	{
		Id vertex;
		Vec tangent, target;
	};
	SpinResult<std::array<Quaternion, 2>> tangent_space(Vec tangent, Vec target);
	struct SpinPencil
	{
		sp::Matrix a, h, s, mass, basis;
		std::vector<Id> component;
		sp::Vector area;
		Id components{};
		Revision topology{};
		static SpinResult<SpinPencil> prepare(const Complex&, const SurfaceDirac&, sp::Input rho,
		                                      std::span<const TangentCondition> boundary = {});
	};
	struct EnergyField
	{
		Spinors lambda, residual;
		sp::Vector eigenvalues, eigen_residual, scale;
		std::vector<Id> multiplicity;
		std::vector<bool> cluster_cut;
		Id iterations{};
	};
	SpinResult<EnergyField> minimize(const SpinPencil&, std::span<const Quaternion> reference = {},
	                                 bool preserve_rms = true);
	struct SignedMode
	{
		double gamma, residual;
		Spinors field;
	};
	struct SignedSpectrum
	{
		std::vector<SignedMode> modes;
		Id common_kernel{}, infinite{}, iterations{};
	};
	SpinResult<SignedSpectrum> signed_spectrum(const SpinPencil&, Id per_branch = 4, double tolerance = 1e-8,
	                                           Id budget = 96);
	struct ExampleField
	{
		Spinors mu;
		sp::Vector rho;
	};
	SpinResult<ExampleField> from_example(const Complex&, const Metric&, const SurfaceDirac&, Positions original,
	                                      Positions example);
} // namespace almond::math::discrete
