#pragma once
#include "almond/math/discrete/surface.hpp"
namespace almond::math::discrete
{
	using Quaternion = linalg::Quat<double>;
	using Spinors = std::vector<Quaternion>;
	inline Quaternion complex_quat(Phase z)
	{
		return {z.real, z.imaginary, 0, 0};
	}
	inline Quaternion tangent_quat(Phase z)
	{
		return {0, 0, z.real, z.imaginary};
	}
	inline double inner(Quaternion a, Quaternion b)
	{
		return linalg::dot(a.coefficients(), b.coefficients());
	}
	inline double length(Quaternion q)
	{
		return linalg::length(q.coefficients());
	}
	inline Quaternion unit(Quaternion q)
	{
		return linalg::UnitQuat<double>::from_quat(q).value().raw();
	}
	enum class SpinError
	{
		topology,
		stale,
		size,
		not_adjacent,
		not_cycle,
		not_lifted,
		vertex,
		ambiguous,
		rank,
		constraint,
		non_finite,
		solver,
		not_hermitian,
		antipodal,
		weights,
		invalid
	};
	struct SpinFailure
	{
		SpinError reason;
		Id degree{}, id{};
	};
	template <class T>
	using SpinResult = std::expected<T, SpinFailure>;
	inline auto spin_error(SpinError reason, Id k = 0, Id id = 0)
	{
		return std::unexpected(SpinFailure{reason, k, id});
	}
	struct FaceFit
	{
		Quaternion frame;
		double largest, smallest;
	};
	/// Fit the polar part of the 3 by 2 differential. Conjugation by the frame maps j,k to world axes.
	SpinResult<FaceFit> fit_face(const Complex&, const Metric&, Id face, Positions);
	SpinResult<Spinors> fit_frames(const Complex&, const Metric&, Positions, std::span<const Quaternion> previous = {});
	SpinResult<Id> common_edge(const Complex&, Id from, Id to);
	SpinResult<std::vector<Id>> dual_path(const Complex&, const topology::Chain&);
	struct SpinStructure
	{
		Revision topology{}, metric{};
		/// Stored from the first incident face to the second. Boundary entries are unused.
		std::vector<Phase> tau;
		static SpinResult<SpinStructure> build(const Complex&, const Metric&);
		static SpinResult<SpinStructure> extract(const Complex&, const Metric&, Positions);
		SpinResult<Phase> lift(const Complex&, Id from, Id to) const;
		SpinResult<bool> quadratic(const Complex&, const Metric&, std::span<const Id> closed) const;
		SpinResult<void> check(const Complex&, const Metric&) const;
		SpinResult<void> repair(const Complex&, const Metric&);
		SpinResult<SpinStructure> gauge(const Complex&, std::span<const int> signs) const;
		SpinResult<SpinStructure> select(const Complex&, const Metric&, std::span<const int> bits) const;
		SpinResult<std::vector<int>> compare(const Complex&, const Metric&, const SpinStructure&) const;
	};
} // namespace almond::math::discrete
