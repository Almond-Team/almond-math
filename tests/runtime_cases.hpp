#pragma once

namespace almond::math::tests
{
	[[nodiscard]] auto algebra_layout() -> bool;
	[[nodiscard]] auto prepared_batch() -> bool;
	[[nodiscard]] auto skinning() -> bool;
	[[nodiscard]] auto pose_camera() -> bool;
	[[nodiscard]] auto lie_ad() -> bool;
	[[nodiscard]] auto forms_ad() -> bool;
	[[nodiscard]] auto tensor_ad() -> bool;
	[[nodiscard]] auto lie_calculus() -> bool;
	[[nodiscard]] auto lie_algebras() -> bool;
	[[nodiscard]] auto lie_groups() -> bool;
	[[nodiscard]] auto spin_consumer() -> bool;
	[[nodiscard]] auto conformal_consumer() -> bool;
	[[nodiscard]] auto projective_consumer() -> bool;
	[[nodiscard]] auto subspaces() -> bool;
	[[nodiscard]] auto exterior_algebra() -> bool;
	[[nodiscard]] auto factorizations() -> bool;
	[[nodiscard]] auto eigen_spectral() -> bool;
	[[nodiscard]] auto algebra_cases() -> bool;
	[[nodiscard]] auto differentiation_cases() -> bool;
	[[nodiscard]] auto planar_numbers() -> bool;
	[[nodiscard]] auto quaternion_numbers() -> bool;
	[[nodiscard]] auto dual_motion() -> bool;
	[[nodiscard]] auto graph_contracts() -> bool;
	[[nodiscard]] auto graph_scene() -> bool;
	[[nodiscard]] auto differences() -> bool;
	[[nodiscard]] auto forward_ad() -> bool;
	[[nodiscard]] auto reverse_ad() -> bool;
	[[nodiscard]] auto higher_ad() -> bool;
	[[nodiscard]] auto vector_calculus() -> bool;
	[[nodiscard]] auto camera_ad() -> bool;
	[[nodiscard]] auto shared_loss() -> bool;
	[[nodiscard]] auto linalg_numeric() -> bool;
	[[nodiscard]] auto geometry_primitives() -> bool;
	[[nodiscard]] auto graphics_camera() -> bool;
	[[nodiscard]] auto ga_products() -> bool;
	[[nodiscard]] auto ga_applications() -> bool;
	[[nodiscard]] auto cga_applications() -> bool;
	[[nodiscard]] auto numerical() -> bool;
	[[nodiscard]] auto gpu_layout() -> bool;
	[[nodiscard]] auto cpu_graphics() -> bool;
	[[nodiscard]] auto batch_transforms() -> bool;
	[[nodiscard]] auto batch_boundaries() -> bool;
	[[nodiscard]] auto batch_numeric() -> bool;

	[[nodiscard]] auto ga_differential() -> bool;
	[[nodiscard]] auto ega3_consumer() -> bool;
	[[nodiscard]] auto pga3_consumer() -> bool;
	[[nodiscard]] auto cga3_consumer() -> bool;

	[[nodiscard]] auto eigen_smoke() -> bool;
	[[nodiscard]] auto eigen_solve() -> bool;
	[[nodiscard]] auto eigen_principal_axes() -> bool;
} // namespace almond::math::tests
