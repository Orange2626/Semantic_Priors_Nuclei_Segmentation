Code repository for "Rethinking Semantic Priors for Point-Supervised Nuclei Segmentation"
https://doi.org/10.5281/zenodo.24686140

Repository contains all code required to replicate the experiments outlined in the paper and is organised as:

Semantic_Priors_Nuclei_Segmentation/
├── environment.yml
├── Annotations_and_Evaluation/
│   ├── DenseNetClustering_save_masks.py, DenseNetClustering_Ablation.py
│   ├── TIL_Anno_save_masks.py, TIL_Anno_sweep.py
│   ├── eval_entropy.py
│   └── clustering.py, LI_AnnoFastv2.py, point_utils.py, instance_metrics.py, voronoi_utils.py
├── FVI_CV/
│   ├── run_fvi_seg.py
│   ├── cnn_gp/
│   └── lib/
└── Downstream_testing/
    ├── train.py
    ├── convert_to_nnunet.py, eval_nnunet.py
    ├── reeval_all.py
    └── common.py

- Annotations_and_Evaluation
    Contains all scripts used to generate and evaluate clustering, TILAnno and disk annotations
    Also contains script for Bayes method evaluation "eval_entropy.py"
    LI_AnnoFastv2.py is a translation of the MATLAB TILAnno pipeline from:
        Zhang et al., "DDTNet: A dense dual-task network for tumor-infiltrating lymphocyte detection and
        segmentation in histopathological images of breast cancer", Medical Image Analysis 78, 102415 (2022).
        https://github.com/ZhangXX54/DDTNet

- FVI_CV
    Minor adaptation to "https://github.com/happenwah/FVI_CV" provided for completeness, code from the paper:  
    "Scalable Uncertainty for Computer Vision with Functional Variational Inference", Eduardo D C Carvalho et al. CVPR 2020.
    Differences from original repository are:
        - Support for additional image augmentations
        - ResNet option added
        - Support for centroid and random point training incorporated into data loading
        - required cnn_gp package provided
        - Adjustments to saving of test and validation visuals

- Downstream_testing
    Contains all code for downstream Unet, Unet++ and nnUnet training and evaluation

Environment:
    conda env create -f environment.yml

Expected dataset file structure is:

<DATASET_ROOT>/
├── train_val_test_split.json        {"train": [...], "val": [...], "test": [...]}
├── train/                           train and val images
│   ├── images/<name>.png
│   ├── masks/<name>.png             instance maps (or <name>.npy)
│   ├── uncertainty{,_50,_10}/       downstream labels, copied from the outputs below
│   ├── cluster_labels{,_50,_10}/
│   ├── cluster_labels_points{,_50,_10}/
│   └── TILAnnos{,_50,_10}/
└── test/
    ├── images/<name>.png
    └── masks/<name>.png

Input / output locations in the scripts are marked with DATA_LOCATION dummy entries.

To reproduce FVI_CV on point annotations run training command as (from FVI_CV, --centroid or --random_points):
    python run_fvi_seg.py --training_mode --dataset histo --resnet --datadir <DATASET_ROOT> --json train_val_test_split.json --classes FG BG --random_points --radius 10 --lp 0.1 --exp_name <exp_name>
Test command:
    python run_fvi_seg.py --test_mode --dataset histo --resnet --datadir <DATASET_ROOT> --json train_val_test_split.json --classes FG BG --base_dir <DIR> --testmodel histo_<exp_name> --exp_name <exp_name>_out
To evaluate run (from Annotations_and_Evaluation, paths set in __main__):
    python eval_entropy.py
To generate maps for downstream training run the test command with a separate data directory holding the images to infer:
    python run_fvi_seg.py --test_mode --dataset histo --resnet --datadir <INFER_ROOT> --json infer_split.json --classes FG BG --base_dir <DIR> --testmodel histo_<exp_name> --exp_name <exp_name>_infer
    where <INFER_ROOT> contains:
        infer_split.json             {"train": [], "val": [], "test": [names of the images to infer]}
        test/images/<name>.png       e.g. copies of or links to <DATASET_ROOT>/train/images
        test/masks/<name>.png        e.g. copies of or links to <DATASET_ROOT>/train/masks

To generate cluster and TILAnno annotations run (from Annotations_and_Evaluation, settings in __main__):
    python DenseNetClustering_save_masks.py
    python TIL_Anno_save_masks.py
To evaluate these run:
    python DenseNetClustering_Ablation.py
    python TIL_Anno_sweep.py

To train the downstream networks run (from Downstream_testing, paths set in common.py):
    # Unet / Unet++
    python train.py --dataset PanNuke --mode cluster --arch unetpp --use_10 --seed 0
    # nnUnet data setup
    python convert_to_nnunet.py --shared_root <DIR>
    nnUNetv2_plan_and_preprocess -d 572 -pl nnUNetPlannerResEncM -c 2d
    python convert_to_nnunet.py --install_splits
    # nnUnet train
    nnUNetv2_train 572 2d 0 -p nnUNetResEncUNetMPlans -tr nnUNetTrainer_250epochs
    nnUNetv2_predict -i $nnUNet_raw/Dataset572_PanNuke_cluster_10/imagesTs -o <PRED_DIR> -d 572 -c 2d -f 0 -p nnUNetResEncUNetMPlans -tr nnUNetTrainer_250epochs -chk checkpoint_final.pth --save_probabilities
    python eval_nnunet.py --dataset PanNuke --mode cluster --use_10 --seed 0 --pred_dir <PRED_DIR>
To evaluate these outputs run:
    python reeval_all.py <OUTPUT_ROOT> --out all_results.csv

For the paper all input images were tiled to 256x256
