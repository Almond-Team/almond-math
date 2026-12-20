#include <algorithm>
#include <array>
#include <span>

#include "almond/math/ga/clifford_space.hpp"
#include "almond/math/ga/multivector.hpp"
#include "almond/math/linalg/vector.hpp"
#include "runtime_cases.hpp"
#include "test_runner.hpp"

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

auto main() -> int
{
	using namespace almond::math::tests;
	return run_cases({
		{algebra_layout, "algebra_layout checks failed.\n"},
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
		{graph_scene, "graph_scene checks failed.\n"},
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
	});
}
