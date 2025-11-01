import os
import cv2
import numpy as np

def check_label_values(label_folder):
    # 遍历标签文件夹中的所有文件
    for filename in os.listdir(label_folder):
        label_path = os.path.join(label_folder, filename)

        # 读取标签图像
        label_image = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)

        # 获取唯一的像素值
        unique_values = np.unique(label_image)

        # 去除255和0之外的像素值
        values_to_check = [value for value in unique_values if value not in [0, 255]]

        # 如果存在其他像素值，输出文件名和对应的像素值
        if values_to_check:
            print(f"File: {filename}, Unexpected Values: {values_to_check}")
        else:
            print(f"File: {filename}, No unexpected values")

if __name__ == "__main__":
    # 指定标签文件夹路径
    label_folder = r"G:\1zl\rLabels"

    # 调用函数进行检查
    check_label_values(label_folder)
