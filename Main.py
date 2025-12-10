import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from numpy import matlib

from DBO import DBO
from DMO import DMO
from DOA import DOA
from Global_Vars import Global_Vars
from Image_Results import Image_Results, Sample_Images
from Model_DenseNet import Model_DenseNet
from Model_GRU import Model_GRU
from Model_LSTM import Model_LSTM
from Model_MobileNet import Model_MobileNet
from Objfun import objfun
from Plot_Results import plotConvResults, plot_Result, plot_seg_results
from Proposed import Proposed
from RSO import RSO


def read_Dataset(path_dir):
    in_dir = os.listdir(path_dir)
    Images = []
    Target = []
    for i in range(len(in_dir)):
        file_dir = path_dir + '/' + in_dir[i]
        file = os.listdir(file_dir)
        for j in range(len(file)):
            print(i, j)
            file_name = file_dir + '/' + file[j]
            data = cv2.imread(file_name)
            width = 512
            height = 512
            dim = (width, height)
            resized_image = cv2.resize(data, dim)
            Images.append(resized_image)
            Target.append(i)

    return Images, Target


def ensure_results_dir(path="Results"):
    Path(path).mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Run Object-Detection pipeline steps.")
    parser.add_argument("--prep-dataset", action="store_true",
                        help="Read images from ./Dataset and generate Image.npy and Target.npy.")
    parser.add_argument("--optimize", action="store_true",
                        help="Run optimization to create Best_Sol.npy/Fitness.npy.")
    parser.add_argument("--classify", action="store_true",
                        help="Run classifiers (GRU, DenseNet, MobileNet, LSTM) and save Eval_Hidden.npy.")
    parser.add_argument("--plots", action="store_true",
                        help="Generate plots and sample figures if required .npy files are present.")
    parser.add_argument("--yolo-weights", default="yolov3.weights",
                        help="Path to yolov3.weights for YOLO-based feature extraction.")
    args = parser.parse_args()

    ensure_results_dir()

    # Step 1: dataset preparation
    if args.prep_dataset:
        out_dir = './Dataset'
        if not os.path.isdir(out_dir):
            print(f"Dataset directory not found at {out_dir}; skipping dataset prep.")
        else:
            data, Target = read_Dataset(out_dir)
            np.save('Image.npy', data)

            df = pd.DataFrame(Target)
            uniq = df[0].unique()
            Tar = np.asarray(df[0])
            target = np.zeros((Tar.shape[0], len(uniq)))  # one-hot encode targets
            for uni in range(len(uniq)):
                index = np.where(Tar == uniq[uni])
                target[index[0], uni] = 1

            np.save('Target.npy', target)
            print("Saved Image.npy and Target.npy")
    else:
        print("Skipping dataset prep (enable with --prep-dataset)")

    # Step 2: optimization
    if args.optimize:
        if not (Path('Image.npy').exists() and Path('Target.npy').exists()):
            print("Missing Image.npy/Target.npy; cannot run optimization.")
        else:
            Data = np.load('Image.npy', allow_pickle=True)
            Target = np.load('Target.npy', allow_pickle=True)
            Global_Vars.Data = Data
            Global_Vars.Target = Target
            Npop = 10
            Chlen = 4  # Hidden Neuron, step per Epoch(Yolov8 and GRU)
            xmin = matlib.repmat([5, 5, 5, 5], Npop, 1)
            xmax = matlib.repmat([255, 50, 255, 50], Npop, 1)
            initsol = np.zeros(xmax.shape)
            for p1 in range(Npop):
                for p2 in range(xmax.shape[1]):
                    initsol[p1, p2] = np.random.uniform(xmin[p1, p2], xmax[p1, p2])
            fname = objfun
            Max_iter = 50

            print("RSO...")
            [bestfit1, fitness1, bestsol1, time1] = RSO(initsol, fname, xmin, xmax, Max_iter)  # RSO

            print("DMO...")
            [bestfit4, fitness4, bestsol4, time4] = DMO(initsol, fname, xmin, xmax, Max_iter)  # DMO

            print("DBO...")
            [bestfit2, fitness2, bestsol2, time2] = DBO(initsol, fname, xmin, xmax, Max_iter)  # DBO

            print("DOA...")
            [bestfit3, fitness3, bestsol3, time3] = DOA(initsol, fname, xmin, xmax, Max_iter)  # DOA

            print("Proposed")
            [bestfit5, fitness5, bestsol5, time5] = Proposed(initsol, fname, xmin, xmax, Max_iter)  # Proposed

            BestSol = [bestsol1, bestsol2, bestsol3, bestsol4, bestsol5]
            np.save('Best_Sol.npy', BestSol)
            print("Saved Best_Sol.npy")
    else:
        print("Skipping optimization (enable with --optimize)")

    # Step 3: classification
    if args.classify:
        required = [Path('Image.npy'), Path('Target.npy'), Path('Best_Sol.npy')]
        if not all(p.exists() for p in required):
            print("Missing one of Image.npy/Target.npy/Best_Sol.npy; cannot run classification.")
        else:
            Feat = np.load('Image.npy', allow_pickle=True)  # loading step
            Target = np.load('Target.npy', allow_pickle=True)  # loading step
            BestSol = np.load('Best_Sol.npy', allow_pickle=True)  # loading step
            EVAL = []
            Epoch = [100, 200, 300, 400, 500]
            for act in range(len(Epoch)):
                print(f"[classify] Epoch setting {Epoch[act]} (index {act})")
                learnperc = round(Feat.shape[0] * 0.75)  # Split Training and Testing Datas
                Train_Data = Feat[:learnperc, :]
                Train_Target = Target[:learnperc, :]
                Test_Data = Feat[learnperc:, :]
                Test_Target = Target[learnperc:, :]
                Eval = np.zeros((10, 5))
                for j in range(BestSol.shape[0]):
                    print(f"[classify][GRU opt] candidate {j+1}/{BestSol.shape[0]} using sol index {j}")
                    sol = np.round(BestSol[j, :]).astype(np.int16)
                    Eval[j, :5], pred = Model_GRU(Feat, Target, Epoch[act], sol)  # GRU With optimization
                print("[classify][DenseNet] training")
                Eval[5, :5], pred1 = Model_DenseNet(Train_Data, Train_Target, Test_Data, Test_Target,
                                                   Epoch[act])  # Model DenseNet
                print("[classify][MobileNet] training")
                Eval[6, :5], pred2 = Model_MobileNet(Train_Data, Train_Target, Test_Data,
                                                    Test_Target, Epoch[act])  # Model AutoEncode
                print("[classify][LSTM] training")
                Eval[7, :5], pred3 = Model_LSTM(Train_Data, Train_Target, Test_Data, Test_Target,
                                               Epoch[act])  # Model LSTM
                print("[classify][GRU base] training")
                Eval[8, :5], pred4 = Model_GRU(Feat, Target, Epoch[act])  # GRU Without optimization
                Eval[9, :5] = Eval[4, :5]
                EVAL.append(Eval)
            np.save('Eval_Hidden.npy', EVAL)  # Save Eval all
            print("Saved Eval_Hidden.npy")
    else:
        print("Skipping classification (enable with --classify)")

    # Step 4: plotting and samples
    if args.plots:
        if Path('Fitness.npy').exists():
            plotConvResults()
        else:
            print("Skipping plotConvResults (Fitness.npy not found)")

        if Path('Eval_Hidden.npy').exists():
            plot_Result()
        else:
            print("Skipping plot_Result (Eval_Hidden.npy not found)")

        if Path('Eval_all1.npy').exists():
            plot_seg_results()
        else:
            print("Skipping plot_seg_results (Eval_all1.npy not found)")

        if Path('Image.npy').exists() and Path('Segmentation_Image.npy').exists():
            Image_Results()
        else:
            print("Skipping Image_Results (Image.npy or Segmentation_Image.npy not found)")

        if Path('Image.npy').exists():
            Sample_Images()
        else:
            print("Skipping Sample_Images (Image.npy not found)")
    else:
        print("Skipping plots (enable with --plots)")


if __name__ == '__main__':
    main()
