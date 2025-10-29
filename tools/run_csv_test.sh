python cityscapes_c_evaluation_csv.py local_configs/segformer/B3/segformer.b3.1024x1024.city.160k.py workdirs_nvidia/segformer.b3.1024x1024.city.16k_CWFA_FineTuning/iter_16000.pth --save_name models_results/segformer_b3/segformer_b3_batchsize_8_1024x1024_CWFA_15_fixed.csv && 

python cityscapes_c_evaluation_csv.py local_configs/segformer/B4/segformer.b4.1024x1024.city.160k.py workdirs_nvidia/segformer.b4.1024x1024.city.16k_CWFA_FineTuning_V100_8GPU/iter_16000.pth --save_name models_results/segformer_b4/segformer_b4_batchsize_8_1024x1024_CWFA_17_fixed_V100_8GPU.csv && 

python cityscapes_c_evaluation_csv.py local_configs/segformer/B4/segformer.b4.1024x1024.city.160k.py workdirs_nvidia/segformer.b4.1024x1024.city.16k_CWFA_FineTuning_A100_4GPU/iter_16000.pth --save_name models_results/segformer_b4/segformer_b4_batchsize_8_1024x1024_CWFA_17_fixed_A100_4GPU.csv &&

python cityscapes_c_evaluation_csv.py local_configs/segformer/B5/segformer.b5.1024x1024.city.160k.py workdirs_nvidia/segformer.b5.1024x1024.city.16k_CWFA_FineTuning_V100_8GPU/iter_16000.pth --save_name models_results/segformer_b5/segformer_b5_batchsize_8_1024x1024_CWFA_17_fixed_V100_8GPU.csv &&

python cityscapes_c_evaluation_csv.py local_configs/segformer/B5/segformer.b5.1024x1024.city.160k.py workdirs_nvidia/segformer.b5.1024x1024.city.16k_CWFA_FineTuning_A100_4GPU/iter_16000.pth --save_name models_results/segformer_b5/segformer_b5_batchsize_8_1024x1024_CWFA_17_fixed_A100_4GPU.csv 
