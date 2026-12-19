#pragma once

namespace almond::math::tests
{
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

	[[nodiscard]] auto ega3_consumer() -> bool;
	[[nodiscard]] auto pga3_consumer() -> bool;
	[[nodiscard]] auto cga3_consumer() -> bool;

	[[nodiscard]] auto eigen_smoke() -> bool;
	[[nodiscard]] auto eigen_solve() -> bool;
	[[nodiscard]] auto eigen_principal_axes() -> bool;
} // namespace almond::math::tests
