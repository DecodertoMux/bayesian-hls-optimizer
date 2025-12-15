set_directive_resource -core RAM_1P_BRAM "backprop" weights1
set_directive_resource -core RAM_1P_BRAM "backprop" weights2
set_directive_resource -core RAM_1P_BRAM "backprop" weights3
set_directive_resource -core RAM_1P_BRAM "backprop" biases1
set_directive_resource -core RAM_1P_BRAM "backprop" biases2
set_directive_resource -core RAM_1P_BRAM "backprop" training_data
set_directive_resource -core RAM_1P_BRAM "backprop" training_targets

set_directive_inline RELU
set_directive_inline add_bias_to_activations

config_compile -pipeline_loops 0
config_array_partition -throughput_driven off

#dim = 7
array_partition,1,[1 2 4 8 16 32 64],[cyclic]
set_directive_array_partition -factor [factor] -type [type] -dim 1 "backprop" activations1 

array_partition,1,[1 2 4 8 16 32 64],[cyclic]
set_directive_array_partition -factor [factor] -type [type] -dim 1 "backprop" activations2

array_partition,1,[1 2 4 8 16 32 64],[cyclic]
set_directive_array_partition -factor [factor] -type [type] -dim 1 "backprop" dactivations1

array_partition,1,[1 2 4 8 16 32 64],[cyclic]
set_directive_array_partition -factor [factor] -type [type] -dim 1 "backprop" dactivations2

array_partition,1,[1 2 4 8 16 32 64],[cyclic]
set_directive_array_partition -factor [factor] -type [type] -dim 1 "backprop" delta_weights1

array_partition,1,[1 2 4 8 16 32 64],[cyclic]
set_directive_array_partition -factor [factor] -type [type] -dim 1 "backprop" delta_weights2

array_partition,1,[1 2 4 8 16 32 64],[cyclic]
set_directive_array_partition -factor [factor] -type [type] -dim 1 "backprop" delta_weights3

array_partition,1,[1 2 4 8 16 32 64],[cyclic]
set_directive_array_partition -factor [factor] -type [type] -dim 1 "backprop" oracle_activations1

array_partition,1,[1 2 4 8 16 32 64],[cyclic]
set_directive_array_partition -factor [factor] -type [type] -dim 1 "backprop" oracle_activations2

array_partition,1,[1 2 4 8 16 32 64],[cyclic]
set_directive_array_partition -factor [factor] -type [type] -dim 1 "backprop" weights1

array_partition,1,[1 2 4 8 16 32 64],[cyclic]
set_directive_array_partition -factor [factor] -type [type] -dim 1 "backprop" weights2

array_partition,1,[1 2 4 8 16 32 64],[cyclic]
set_directive_array_partition -factor [factor] -type [type] -dim 1 "backprop" weights3

array_partition,1,[1 2 4 8 16 32 64],[cyclic]
set_directive_array_partition -factor [factor] -type [type] -dim 1 "backprop" biases1

array_partition,1,[1 2 4 8 16 32 64],[cyclic]
set_directive_array_partition -factor [factor] -type [type] -dim 1 "backprop" biases2

array_partition,1,[1 2 4 8 16 32 64],[cyclic]
set_directive_array_partition -factor [factor] -type [type] -dim 1 "backprop" training_data

array_partition,1,[1 2 4 8 16 32 64],[cyclic]
set_directive_array_partition -factor [factor] -type [type] -dim 1 "backprop" training_targets


#dim = 7 
loop_opt,1,2
0,up_weight_loop1,pipeline,unroll,[2 4 8 16 32 64]
set_directive_unroll -factor [factor] update_weights/up_weight_loop1
set_directive_pipeline update_weights/up_weight_loop1

loop_opt,1,2
0,up_weight_loop2,pipeline,unroll,[2 4 8 16 32 64]
set_directive_unroll -factor [factor] update_weights/up_weight_loop2
set_directive_pipeline update_weights/up_weight_loop2

loop_opt,1,2
0,up_weight_loop3,pipeline,unroll,[2 4 8 16 32 64]
set_directive_unroll -factor [factor] update_weights/up_weight_loop3
set_directive_pipeline update_weights/up_weight_loop3

loop_opt,1,2
0,up_weight_loop4,pipeline,unroll,[2 4 8 16 32 64]
set_directive_unroll -factor [factor] update_weights/up_weight_loop4
set_directive_pipeline update_weights/up_weight_loop4

loop_opt,1,2
0,up_weight_loop5,pipeline,unroll,[2 4 8 16 32 64]
set_directive_unroll -factor [factor] update_weights/up_weight_loop5
set_directive_pipeline update_weights/up_weight_loop5

loop_opt,1,2
0,up_weight_loop6,pipeline,unroll,[2 4 8 16 32 64]
set_directive_unroll -factor [factor] update_weights/up_weight_loop6
set_directive_pipeline update_weights/up_weight_loop6

loop_opt,1,2
0,up_weight_loop7,pipeline,unroll,[2 4 8 16 32 64]
set_directive_unroll -factor [factor] update_weights/up_weight_loop7
set_directive_pipeline update_weights/up_weight_loop7

loop_opt,1,2
0,up_weight_loop8,pipeline,unroll,[2 4 8 16 32 64]
set_directive_unroll -factor [factor] update_weights/up_weight_loop8
set_directive_pipeline update_weights/up_weight_loop8

loop_opt,1,2
0,up_weight_loop9,pipeline,unroll,[2 4 8 16 32 64]
set_directive_unroll -factor [factor] update_weights/up_weight_loop9
set_directive_pipeline update_weights/up_weight_loop9

loop_opt,1,2
0,up_weight_loop10,pipeline,unroll,[2 4 8 16 32 64]
set_directive_unroll -factor [factor] update_weights/up_weight_loop10
set_directive_pipeline update_weights/up_weight_loop10

#dim = 7
loop_opt,1,2
0,compute_loop_delta_matrix_weights1,pipeline,unroll,[2 4 8 16 32 64]
set_directive_unroll -factor [factor] get_delta_matrix_weights1/delta_matrix_weights1_loop
set_directive_pipeline get_delta_matrix_weights1/delta_matrix_weights1_loop

loop_opt,1,2
0,compute_loop_delta_matrix_weights2,pipeline,unroll,[2 4 8 16 32 64]
set_directive_unroll -factor [factor] get_delta_matrix_weights2/delta_matrix_weights2_loop
set_directive_pipeline get_delta_matrix_weights2/delta_matrix_weights2_loop

loop_opt,1,2
0,compute_loop_delta_matrix_weights3,pipeline,unroll,[2 4 8 16 32 64]
set_directive_unroll -factor [factor] get_delta_matrix_weights3/delta_matrix_weights3_loop
set_directive_pipeline get_delta_matrix_weights3/delta_matrix_weights3_loop

loop_opt,1,2
0,compute_loop_activations1,pipeline,unroll,[2 4 8 16 32 64]
set_directive_unroll -factor [factor] get_oracle_activations1/activations1_loop
set_directive_pipeline get_oracle_activations1/activations1_loop

loop_opt,1,2
0,compute_loop_activations2,pipeline,unroll,[2 4 8 16 32 64]
set_directive_unroll -factor [factor] get_oracle_activations2/activations2_loop
set_directive_pipeline get_oracle_activations2/activations2_loop

loop_opt,1,2
0,compute_loop_mvp_product_loop1,pipeline,unroll,[2 4 8 16 32 64]
set_directive_unroll -factor [factor] matrix_vector_product_with_bias_output_layer/mvp_product_loop1
set_directive_pipeline matrix_vector_product_with_bias_output_layer/mvp_product_loop1

loop_opt,1,2
0,compute_loop_mvp_product_loop2,pipeline,unroll,[2 4 8 16 32 64]
set_directive_unroll -factor [factor] matrix_vector_product_with_bias_second_layer/mvp_product_loop2
set_directive_pipeline matrix_vector_product_with_bias_second_layer/mvp_product_loop2

loop_opt,1,2
0,compute_loop_mvp_product_input_loop,pipeline,unroll,[2 4 8 16 32 64]
set_directive_unroll -factor [factor] matrix_vector_product_with_bias_input_layer/mvp_product_input_loop
set_directive_pipeline matrix_vector_product_with_bias_input_layer/mvp_product_input_loop
