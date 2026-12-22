#include <algorithm>
#include <array>
#include <span>

#include "almond/math/ga/clifford_space.hpp"
#include "almond/math/ga/multivector.hpp"
#include "almond/math/linalg/vector.hpp"
#include "fourier_cases.hpp"
#include "fractals/cases.hpp"
#include "fractals/extended_cases.hpp"
#include "harmonic_cases.hpp"
#include "runtime_cases.hpp"
#include "sampling_cases.hpp"
#include "tangent_cases.hpp"
#include "test_runner.hpp"
#ifdef ALMOND_TEST_POCKETFFT
#include "comparison/providers.hpp"
#endif

namespace
{
	template <typename T>
	constexpr auto euclidean_product_agrees_with_dot() -> bool
	{
		using Vector = almond::math::linalg::Vec<T, 3>;
		using Algebra =
			almond::math::ga::CliffordSpace<typename Vector::space_type, almond::math::ga::DiagonalMetric<1, 1, 1>>;
		constexpr auto blade_count = almond::math::algebra_traits<Algebra>::blade_count;
		constexpr std::array first{T{1}, T{2}, T{0}};
		constexpr std::array second{T{3}, T{4}, T{0}};
		constexpr std::array expected{T{11}, T{0}, T{0}, T{-2}, T{0}, T{0}, T{0}, T{0}};
		constexpr std::array expected_reverse{T{11}, T{0}, T{0}, T{2}, T{0}, T{0}, T{0}, T{0}};
		Vector first_vector;
		Vector second_vector;
		std::ranges::copy(first, first_vector.coefficients().data());
		std::ranges::copy(second, second_vector.coefficients().data());
		const auto forward = almond::math::ga::geometric_product<Algebra>(first_vector, second_vector);
		const auto reverse = almond::math::ga::geometric_product<Algebra>(second_vector, first_vector);
		const auto coefficients = std::span{forward.coefficients().data(), blade_count};
		const auto reverse_coefficients = std::span{reverse.coefficients().data(), blade_count};
		return coefficients.front() == almond::math::linalg::dot(first_vector, second_vector) &&
		       std::ranges::equal(coefficients, expected) && std::ranges::equal(reverse_coefficients, expected_reverse);
	}
} // namespace

auto gs_baseline_tests() -> bool;
auto gs_motion_ad_tests() -> bool;
auto gs_appearance_ad_tests() -> bool;
auto gs_batch_tests() -> bool;
auto gs_projection_ad_tests() -> bool;
auto gs_graph_tests() -> bool;
auto gs_temporal_tests() -> bool;
auto gs_processing_tests() -> bool;
auto gs_conditional_ad_tests() -> bool;
auto gs_motion_tests() -> bool;
auto gs_appearance_tests() -> bool;
auto gs_conditional_tests() -> bool;
auto gs_editing_tests() -> bool;
auto gs_projection_tests() -> bool;

auto main() -> int
{
	using namespace almond::math::tests;
	return run_cases({
		{gs_baseline_tests, "GS reference and activation checks failed.\n"},
		{gs_motion_ad_tests, "GS motion_ad checks failed.\n"},
		{gs_appearance_ad_tests, "GS appearance_ad checks failed.\n"},
		{gs_batch_tests, "GS batch checks failed.\n"},
		{gs_projection_ad_tests, "GS projection_ad checks failed.\n"},
		{gs_graph_tests, "GS graph checks failed.\n"},
		{gs_temporal_tests, "GS temporal checks failed.\n"},
		{gs_processing_tests, "GS processing checks failed.\n"},
		{gs_conditional_ad_tests, "GS conditional_ad checks failed.\n"},
		{gs_motion_tests, "GS motion checks failed.\n"},
		{gs_appearance_tests, "GS appearance checks failed.\n"},
		{gs_conditional_tests, "GS conditional checks failed.\n"},
		{gs_editing_tests, "GS editing checks failed.\n"},
		{gs_projection_tests, "GS projection checks failed.\n"},
#ifdef ALMOND_TEST_POCKETFFT
		{pocketfft_control, "Independent FFT reference failed.\n"},
#endif
		{spectral_layout, "Spectral and probability layout checks failed.\n"},
		{spectral_consumers, "spectral_consumers checks failed.\n"},
		{clifford_fourier, "clifford_fourier checks failed.\n"},
		{random_fields, "random_fields checks failed.\n"},
		{point_processes, "point_processes checks failed.\n"},
		{chain_statistics, "chain_statistics checks failed.\n"},
		{finite_chains, "finite_chains checks failed.\n"},
		{spherical_details, "spherical_details checks failed.\n"},
		{wavelet_mesh, "wavelet_mesh checks failed.\n"},
		{wavelet_grid, "wavelet_grid checks failed.\n"},
		{fft_schedule, "fft_schedule checks failed.\n"},
		{device_factors, "device_factors checks failed.\n"},
		{fft_products, "fft_products checks failed.\n"},
		{fft_chebyshev, "fft_chebyshev checks failed.\n"},
		{cosine_fft, "cosine_fft checks failed.\n"},
		{split_fft, "split_fft checks failed.\n"},
		{tensor_fft, "tensor_fft checks failed.\n"},
		{real_fft, "real_fft checks failed.\n"},
		{complex_fft, "complex_fft checks failed.\n"},
		{direct_fourier, "direct_fourier checks failed.\n"},
		{fourier_layout, "fourier_layout checks failed.\n"},
		{psh_batch, "psh_batch checks failed.\n"},
		{psh_filter, "psh_filter checks failed.\n"},
		{psh_projection, "psh_projection checks failed.\n"},
		{mueller, "mueller checks failed.\n"},
		{stokes, "stokes checks failed.\n"},
		{sh_filter, "sh_filter checks failed.\n"},
		{sh_diff, "sh_diff checks failed.\n"},
		{sh_rotation, "sh_rotation checks failed.\n"},
		{sh_gram, "sh_gram checks failed.\n"},
		{sh_projection, "sh_projection checks failed.\n"},
		{sh_basis, "sh_basis checks failed.\n"},
		{sampling_budget, "sampling_budget checks failed.\n"},
		{sampling_estimates, "sampling_estimates checks failed.\n"},
		{variance_reduction, "variance_reduction checks failed.\n"},
		{mis, "mis checks failed.\n"},
		{importance, "importance checks failed.\n"},
		{surface_attributes, "surface_attributes checks failed.\n"},
		{surface_draws, "surface_draws checks failed.\n"},
		{simplex_draws, "simplex_draws checks failed.\n"},
		{geometric_draws, "geometric_draws checks failed.\n"},
		{tangent_input, "Tangent input validation failed.\n"},
		{tangent_generation, "MikkTSpace comparison failed.\n"},
		{tangent_indexing, "Tangent reindexing failed.\n"},
		{algebra_layout, "algebra_layout checks failed.\n"},
		{surface_consumers, "surface_consumers checks failed.\n"},
		{stokes_solution, "stokes_solution checks failed.\n"},
		{rim_diagnostics, "rim_diagnostics checks failed.\n"},
		{metric_recovery, "metric_recovery checks failed.\n"},
		{shape_hinge, "shape_hinge checks failed.\n"},
		{shape_feedback, "shape_feedback checks failed.\n"},
		{frame_projection, "frame_projection checks failed.\n"},
		{shape_optimizer, "shape_optimizer checks failed.\n"},
		{shape_variation, "shape_variation checks failed.\n"},
		{shape_pairs, "shape_pairs checks failed.\n"},
		{shape_inputs, "shape_inputs checks failed.\n"},
		{spin_conformal, "spin_conformal checks failed.\n"},
		{edge_projection, "edge_projection checks failed.\n"},
		{edge_polynomials, "edge_polynomials checks failed.\n"},
		{spin_examples, "spin_examples checks failed.\n"},
		{spin_eigenfields, "spin_eigenfields checks failed.\n"},
		{dirac_blocks, "dirac_blocks checks failed.\n"},
		{surface_spin, "surface_spin checks failed.\n"},
		{surface_modes, "surface_modes checks failed.\n"},
		{heat_distance, "heat_distance checks failed.\n"},
		{surface_loads, "surface_loads checks failed.\n"},
		{cage_deformation, "cage_deformation checks failed.\n"},
		{round_surface, "round_surface checks failed.\n"},
		{intrinsic_surfaces, "intrinsic_surfaces checks failed.\n"},
		{hodge_projection, "hodge_projection checks failed.\n"},
		{whitney_elements, "whitney_elements checks failed.\n"},
		{triangle_masses, "triangle_masses checks failed.\n"},
		{cochain_stokes, "cochain_stokes checks failed.\n"},
		{implicit_solution, "implicit_solution checks failed.\n"},
		{sparse_systems, "sparse_systems checks failed.\n"},
		{sparse_storage, "sparse_storage checks failed.\n"},
		{chain_complexes, "chain_complexes checks failed.\n"},
		{surface_connectivity, "surface_connectivity checks failed.\n"},
		{indexed_views, "indexed_views checks failed.\n"},
		{cage_weights, "cage_weights checks failed.\n"},
		{simplex_elements, "simplex_elements checks failed.\n"},
		{geometric_integrals, "geometric_integrals checks failed.\n"},
		{ordered_derivatives, "ordered_derivatives checks failed.\n"},
		{surface_curvature, "surface_curvature checks failed.\n"},
		{transport_paths, "transport_paths checks failed.\n"},
		{levi_civita_connection, "levi_civita checks failed.\n"},
		{dirac_symbols, "dirac_symbols checks failed.\n"},
		{hodge_dirac, "hodge_dirac checks failed.\n"},
		{moving_forms, "moving_forms checks failed.\n"},
		{curvilinear, "curvilinear checks failed.\n"},
		{volume_form, "volume_form checks failed.\n"},
		{chart_derivatives, "chart_derivatives checks failed.\n"},
		{coordinate_frames, "coordinate_frames checks failed.\n"},
		{geometric_fields, "geometric_fields checks failed.\n"},
		{chart_atlas, "chart_atlas checks failed.\n"},
		{coordinate_maps, "coordinate_maps checks failed.\n"},
		{coordinate_axes, "coordinate_axes checks failed.\n"},
		{index_symbols, "index_symbols checks failed.\n"},
		{geometry_report, "geometry_report checks failed.\n"},
		{surface_cases, "surface_cases checks failed.\n"},
		{prepared_batch, "prepared_batch checks failed.\n"},
		{skinning, "skinning checks failed.\n"},
		{pose_camera, "pose_camera checks failed.\n"},
		{lie_ad, "lie_ad checks failed.\n"},
		{forms_ad, "forms_ad checks failed.\n"},
		{tensor_ad, "tensor_ad checks failed.\n"},
		{lie_calculus, "lie_calculus checks failed.\n"},
		{lie_algebras, "lie_algebras checks failed.\n"},
		{lie_groups, "lie_groups checks failed.\n"},
		{subspaces, "subspaces checks failed.\n"},
		{exterior_algebra, "exterior_algebra checks failed.\n"},
		{factorizations, "factorizations checks failed.\n"},
		{algebra_cases, "algebra_cases checks failed.\n"},
		{differentiation_cases, "differentiation_cases checks failed.\n"},
		{planar_numbers, "planar_numbers checks failed.\n"},
		{quaternion_numbers, "quaternion_numbers checks failed.\n"},
		{dual_motion, "dual_motion checks failed.\n"},
		{graph_contracts, "graph_contracts checks failed.\n"},
		{graph_lifetime, "graph_lifetime checks failed.\n"},
		{graph_scene, "graph_scene checks failed.\n"},
		{fractal_counters, "fractal counter checks failed.\n"},
		{fractal_expression, "fractal expression checks failed.\n"},
		{fractal_composition, "fractal composition checks failed.\n"},
		{fractal_parameters, "fractal parameters checks failed.\n"},
		{fractal_dimension, "fractal dimension checks failed.\n"},
		{fractal_tangent, "fractal tangent checks failed.\n"},
		{fractal_returns, "fractal returns checks failed.\n"},
		{fractal_flows, "fractal flows checks failed.\n"},
		{fractal_maps, "fractal maps checks failed.\n"},
		{fractal_sections, "fractal sections checks failed.\n"},
		{fractal_instances, "fractal instances checks failed.\n"},
		{fractal_lsystem, "fractal lsystem checks failed.\n"},
		{fractal_cells, "fractal cells checks failed.\n"},
		{fractal_curves, "fractal curves checks failed.\n"},
		{fractal_traversal, "fractal traversal checks failed.\n"},
		{fractal_accumulate, "fractal accumulate checks failed.\n"},
		{fractal_streams, "fractal streams checks failed.\n"},
		{fractal_catalogue, "fractal catalogue checks failed.\n"},
		{fractal_flame, "fractal flame checks failed.\n"},
		{fractal_choices, "fractal choices checks failed.\n"},
		{fractal_branch, "fractal branch checks failed.\n"},
		{fractal_grid, "fractal grid checks failed.\n"},
		{fractal_isosurface, "fractal isosurface checks failed.\n"},
		{fractal_march, "fractal march checks failed.\n"},
		{fractal_distance, "fractal distance checks failed.\n"},
		{fractal_spatial, "fractal spatial checks failed.\n"},
		{fractal_fold, "fractal fold checks failed.\n"},
		{fractal_extensions, "fractal extensions checks failed.\n"},
		{fractal_algebraic, "fractal algebraic checks failed.\n"},
		{fractal_sage, "fractal sage checks failed.\n"},
		{fractal_octonion, "fractal octonion checks failed.\n"},
		{fractal_julibrot, "fractal julibrot checks failed.\n"},
		{fractal_slice, "fractal slice checks failed.\n"},
		{fractal_rotation, "fractal rotation checks failed.\n"},
		{fractal_projection, "fractal projection checks failed.\n"},
		{fractal_rectangular, "fractal rectangular checks failed.\n"},
		{fractal_frame, "fractal frame checks failed.\n"},
		{fractal_schedule, "fractal schedule checks failed.\n"},
		{fractal_density, "fractal density checks failed.\n"},
		{fractal_variation, "fractal variation checks failed.\n"},
		{fractal_basins, "fractal basins checks failed.\n"},
		{fractal_critical, "fractal critical checks failed.\n"},
		{fractal_complex, "fractal complex checks failed.\n"},
		{fractal_powers, "fractal powers checks failed.\n"},
		{fractal_publication, "fractal publication checks failed.\n"},
		{fractal_versions, "fractal versions checks failed.\n"},
		{fractal_selection, "fractal selection checks failed.\n"},
		{fractal_graph, "fractal graph checks failed.\n"},
		{fractal_batch, "fractal batch checks failed.\n"},
		{fractal_checkpoint, "fractal checkpoint checks failed.\n"},
		{fractal_observations, "fractal observations checks failed.\n"},
		{fractal_stopping, "fractal stopping checks failed.\n"},
		{differences, "differences checks failed.\n"},
		{forward_ad, "forward_ad checks failed.\n"},
		{reverse_ad, "reverse_ad checks failed.\n"},
		{higher_ad, "higher_ad checks failed.\n"},
		{vector_calculus, "vector_calculus checks failed.\n"},
		{camera_ad, "camera_ad checks failed.\n"},
		{shared_loss, "shared_loss checks failed.\n"},
		{linalg_numeric, "Linear algebra numerical checks failed.\n"},
		{numerical, "Numerical API checks failed.\n"},
		{gpu_layout, "GPU exchange checks failed.\n"},
		{geometry_primitives, "Geometric primitive checks failed.\n"},
		{graphics_camera, "Camera projection checks failed.\n"},
		{cpu_graphics, "CPU graphics checks failed.\n"},
		{ga_products, "Dense Clifford product checks failed.\n"},
		{ga_applications, "Applied geometric algebra checks failed.\n"},
		{cga_applications, "Conformal geometric algebra checks failed.\n"},
		{euclidean_product_agrees_with_dot<float>, "The Euclidean geometric product for float disagrees with dot.\n"},
		{euclidean_product_agrees_with_dot<double>, "The Euclidean geometric product for double disagrees with dot.\n"},
		{batch_transforms, "Batch transform checks failed.\n"},
		{batch_numeric, "Batch numeric checks failed.\n"},
		{batch_sampling, "Batch sampling failed.\n"},
	});
}
