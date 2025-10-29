import os
import subprocess
import time
import argparse
from tools.my_test import main
from mmcv.utils import DictAction
import pandas as pd
import numpy as np

def parse_args():
    parser = argparse.ArgumentParser(
        description='mmseg test (and eval) a model')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument(
        '--aug-test', action='store_true', help='Use Flip and Multi scale aug')
    parser.add_argument('--out', default='work_dirs/res.pkl', help='output result file in pickle format')
    parser.add_argument(
        '--format-only',
        action='store_true',
        help='Format the output results without perform evaluation. It is'
        'useful when you want to format the result to a specific format and '
        'submit it to the test server')
    parser.add_argument(
        '--eval',
        type=str,
        nargs='+',
        default='mIoU',
        help='evaluation metrics, which depends on the dataset, e.g., "mIoU"'
        ' for generic datasets, and "cityscapes" for Cityscapes')
    parser.add_argument('--show', action='store_true', help='show results')
    parser.add_argument(
        '--show-dir', help='directory where painted images will be saved')
    parser.add_argument(
        '--gpu-collect',
        action='store_true',
        help='whether to use gpu to collect results.')
    parser.add_argument(
        '--tmpdir',
        help='tmp directory used for collecting results from multiple '
        'workers, available when gpu_collect is not specified')
    parser.add_argument(
        '--options', nargs='+', action=DictAction, help='custom options')
    parser.add_argument(
        '--eval-options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)

    parser.add_argument('--data_root', type=str, default=None)

    parser.add_argument('--save_name', type=str, default=None)

    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    return args

if __name__ == "__main__": 
    """
    This is a Python script that evaluates the performance of an image segmentation model on the Cityscapes-C dataset,
    which consists of corrupted images generated from the Cityscapes dataset.
    The script reads a list of image directories containing different types and levels of corruptions, such as 
    impulse noise, Gaussian noise, speckle noise, and shot noise, as well as combinations of these corruptions.

    For each corruption type and severity level, the script runs the model on the corresponding corrupted images,
    and calculates the mIoU score, and save it in a csv file with corresponding name. We also save the mean over 
    the severities and the retention rate. 

    !!Cityscapes-c dataset should be saved in ../datasets/cityscapes_synthetic_corruptions with the same format as
    Cityscapes val set e.g, ../datasets/cityscapes_synthetic_corruptions/gaussian_noise/3/leftImg8bit/val/ 

    In the current implementation we also need the ground truth masks in each corruptions 
    e.g, ../datasets/cityscapes_synthetic_corruptions/gaussian_noise/3/gtFine/val/
    """
    args = parse_args()

    img_dirs = os.listdir('../datasets/cityscapes_synthetic_corruptions')
    levels_all = [1,2,3,4,5]
    levels_noise = [1,2,3]
    # init dict  to keep track of each corruption & severity iou
    corruptions_dict = {}
    # clean mIoU
    miou_clean = main(args)
    print("Clean IoU: {}".format(miou_clean))

    for cor in img_dirs:
        corruptions_dict[cor] = []
        if cor in ['impulse_noise', 'gaussian_noise', 'speckle_noise','shot_noise']:
            levels = levels_noise
        else:
            levels = levels_all

        for cor_level in levels:
            print('Corruption {} level {}'.format(cor, cor_level))
            img_dir_path = os.path.join('../datasets/cityscapes_synthetic_corruptions', cor , str(cor_level))

            args.data_root = img_dir_path
            miou = main(args)
            corruptions_dict[cor].append(miou)

        print("Mean IoU for corruption: {} is: {}".format(cor, np.asarray(corruptions_dict[cor]).mean()))



    # compute mean over severities and retention rate 
    for cor in img_dirs:
        miou_sev = np.asarray(corruptions_dict[cor])
        miou_mean = miou_sev.mean()
        miou_ret = (1 - (miou_clean - miou_mean)/miou_clean)*100

        # append none for sev 4 and 5 for noise types
        if cor in ['impulse_noise', 'gaussian_noise', 'speckle_noise','shot_noise']:
            corruptions_dict[cor].append(None)
            corruptions_dict[cor].append(None)

        corruptions_dict[cor].append(miou_clean)
        corruptions_dict[cor].append(miou_mean)
        corruptions_dict[cor].append(miou_ret)
    # save as pandas df
    df = pd.DataFrame(data=corruptions_dict)
    df.index = ['Sev 1', 'Sev 2', 'Sev 3', 'Sev 4', 'Sev 5', 'Clean', 'MIOU', 'MIOU_retention']

    print(df)
    # save dataframe
    df.to_csv(args.save_name) 

