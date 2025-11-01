import os
import cv2
import shutil

def calculate_pixel_sum(image_path):
    # 读取图像
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)  # 以灰度图形式读取图像

    # 计算像素值总和
    pixel_sum = image.sum()

    return pixel_sum

import os
import shutil

def keep_matching_files(source_folder, destination_folder):
    # 创建目标文件夹，如果不存在的话
    if not os.path.exists(destination_folder):
        os.makedirs(destination_folder)
    list1 = os.listdir(destination_folder)
    # 遍历源文件夹中的所有文件
    for filename in os.listdir(source_folder):

        if filename not in list1:
            os.remove(os.path.join(source_folder,filename))






def process_folder(input_folder):
    # 遍历第一个文件夹，统计像素值总和不为0的图片文件名
    valid_images = []
    for filename in os.listdir(input_folder):
        image_path = os.path.join(input_folder, filename)
        pixel_sum = calculate_pixel_sum(image_path)

        # 如果像素值总和不为0，将文件名添加到列表
        if pixel_sum != 0:
            valid_images.append(filename)
    return valid_images



if __name__ == "__main__":
    # 指定两个文件夹路径
    folder1_path = r"G:\1zl\label"
    folder2_path = r"G:\1zl\image"
    f1 = r"G:\1zl\rLabels"
    f2 = r"G:\1zl\rImages"


    temp_list = process_folder(folder1_path)
    for i in temp_list:
        shutil.copy2(os.path.join(folder1_path,i), os.path.join(f1,i))
    # keep_matching_files(folder2_path, f1)

    # 处理第二个文件夹
    # process_folder(folder2_path, folder2_path)
    #
    # # 删除临时文件夹
    # shutil.rmtree(temp_folder)
