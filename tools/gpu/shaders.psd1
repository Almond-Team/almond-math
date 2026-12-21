@{
    Api = '1.1'
    Modules = @('types','numeric','differentiation','coefficients','polynomial','interpolation','quadrature','linalg','transforms','camera','color','packing','geometry','sampling','ga/ega3','ga/pga3','ga/cga3','algebra_types','algebra_tensor','algebra_groups','pose','skinning')
    Variants = @('precise-column','precise-row','fast-column')
    Programs = @(
        @{ Name='foundations'; File='tests/gpu/shaders/foundations.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='volume'; File='tests/gpu/shaders/volume.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='algebra'; File='tests/gpu/shaders/algebra.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column','precise-row') }
        @{ Name='vertex'; File='examples/shaders/consumer.slang'; Stage='vertex'; Entry='vertexMain' }
        @{ Name='fragment'; File='examples/shaders/consumer.slang'; Stage='fragment'; Entry='fragmentMain' }
        @{ Name='copy32'; File='tests/gpu/shaders/copy.slang'; Stage='compute'; Entry='main'; Defines=@('GROUP_SIZE=32') }
        @{ Name='copy'; File='tests/gpu/shaders/copy.slang'; Stage='compute'; Entry='main'; Defines=@('GROUP_SIZE=64') }
        @{ Name='matrix'; File='tests/gpu/shaders/matrix.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column','precise-row') }
        @{ Name='layout'; File='tests/gpu/shaders/layout.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column','precise-row') }
        @{ Name='numeric'; File='tests/gpu/shaders/numeric.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column','fast-column') }
        @{ Name='shapes'; File='tests/gpu/shaders/shapes.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='linalg'; File='tests/gpu/shaders/linalg.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='transforms'; File='tests/gpu/shaders/transforms.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='camera_diff'; File='tests/gpu/shaders/camera_diff.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='camera'; File='tests/gpu/shaders/camera.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='packing'; File='tests/gpu/shaders/packing.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='half'; File='tests/gpu/shaders/half.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='compact'; File='tests/gpu/shaders/compact.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='color'; File='tests/gpu/shaders/color.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='geometry'; File='tests/gpu/shaders/geometry.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='samples'; File='tests/gpu/shaders/samples.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column'); Defines=@('BLOCK_SIZE=64') }
        @{ Name='samples32'; File='tests/gpu/shaders/samples.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column'); Defines=@('BLOCK_SIZE=32') }
        @{ Name='blue'; File='tests/gpu/shaders/blue.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='variation'; File='examples/shaders/variation.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='ga'; File='tests/gpu/shaders/ga.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='measure_affine'; File='tests/gpu/measure/affine.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='measure_xyz'; File='tests/gpu/measure/affine_xyz.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='measure_normal'; File='tests/gpu/measure/normal.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='measure_camera'; File='tests/gpu/measure/camera.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='measure_pack'; File='tests/gpu/measure/pack.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='measure_sample'; File='tests/gpu/measure/sample.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='measure_ega'; File='tests/gpu/measure/ega.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='measure_pga'; File='tests/gpu/measure/pga.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='measure_cga'; File='tests/gpu/measure/cga.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
    )
}
