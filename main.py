from dataset.preprocess import Preprocess
import pandas as pd

csv_path = "dataset/student_failure/train.csv"
dataset = pd.read_csv(csv_path)
Preprocess.display_dataset_infos(dataset)