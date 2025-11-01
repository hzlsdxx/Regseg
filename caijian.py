import cv2
import os

def sliding_window(image, window_size, step_size):
    windows = []
    image_height, image_width = image.shape[:2]

    for y in range(0, image_height - window_size[1] + 1, step_size):
        for x in range(0, image_width - window_size[0] + 1, step_size):
            window = image[y:y + window_size[1], x:x + window_size[0]]
            windows.append(window)

    return windows

def crop_images_in_folder(input_folder, output_folder, window_size=512, step_size=512):
    # 创建输出文件夹
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # 遍历输入文件夹中的所有图像文件
    for filename in os.listdir(input_folder):
        input_path = os.path.join(input_folder, filename)

        # 读取图像
        image = cv2.imread(input_path)

        if image is not None:
            # 使用滑动窗口裁剪图像
            windows = sliding_window(image, (window_size, window_size), step_size)

            # 保存裁剪后的图像
            for i, window in enumerate(windows):
                filename1 = filename[:-4]
                output_path = os.path.join(output_folder, filename1+"window_"+ str(i) +".png")
                cv2.imwrite(output_path, window)

# 指定输入和输出文件夹
input_folder = r"G:\1zl\qd"
output_folder = r"G:\1zl\label"

# 执行批量裁剪
crop_images_in_folder(input_folder, output_folder)
