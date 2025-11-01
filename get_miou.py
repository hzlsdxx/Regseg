import os

from PIL import Image
from tqdm import tqdm
import cv2
from unet import Unet
from utils.utils_metrics import compute_mIoU, show_results

'''
进行指标评估需要注意以下几点：
1、该文件生成的图为灰度图，因为值比较小，按照JPG形式的图看是没有显示效果的，所以看到近似全黑的图是正常的。
2、该文件计算的是验证集的miou，当前该库将测试集当作验证集使用，不单独划分测试集
3、仅有按照VOC格式数据训练的模型可以利用这个文件进行miou的计算。
'''

if __name__ == "__main__":
    # ---------------------------------------------------------------------------#
    #   miou_mode用于指定该文件运行时计算的内容
    #   miou_mode为0代表整个miou计算流程，包括获得预测结果、计算miou。
    #   miou_mode为1代表仅仅获得预测结果。
    #   miou_mode为2代表仅仅计算miou。
    # ---------------------------------------------------------------------------#
    miou_mode = 0
    # ------------------------------#
    #   分类个数+1、如2+1
    # ------------------------------#
    num_classes = 2
    # --------------------------------------------#
    #   区分的种类，和json_to_dataset里面的一样
    # --------------------------------------------#
    name_classes = ["_background_", "crack"]
    # name_classes    = ["_background_","cat","dog"]
    # -------------------------------------------------------#
    #   指向VOC数据集所在的文件夹
    #   默认指向根目录下的VOC数据集
    # -------------------------------------------------------#
    VOCdevkit_path = 'fjcrack'

    image_ids = open(os.path.join(VOCdevkit_path, "ImageSets/Segmentation/trainval.txt"), 'r').read().splitlines()
    gt_dir = os.path.join(VOCdevkit_path, "Labels/")
    miou_out_path = "miou_crack500tofj"
    # pred_dir1 = os.path.join(miou_out_path, 'level1')
    # pred_dir2 = os.path.join(miou_out_path, 'level2')
    # pred_dir3 = os.path.join(miou_out_path, 'level3')
    # pred_dir4 = os.path.join(miou_out_path, 'level4')
    # pred_dir5 = os.path.join(miou_out_path, 'level5')
    pred_dir = os.path.join(miou_out_path, 'pred')


    if miou_mode == 0 or miou_mode == 1:
        if not os.path.exists(pred_dir):
            # os.makedirs(pred_dir1)
            # os.makedirs(pred_dir2)
            # os.makedirs(pred_dir3)
            # os.makedirs(pred_dir4)
            # os.makedirs(pred_dir5)
            os.makedirs(pred_dir)

        print("Load model.")
        unet = Unet()
        print("Load model done.")

        print("Get predict result.")
        for image_id in tqdm(image_ids):
            image_path = os.path.join(VOCdevkit_path, "Images/" + image_id + ".jpg")
            image = Image.open(image_path)
            image1 = unet.get_miou_png(image)
            # image1 = unet.get_miou_png(Images)[1]
            # image2 = unet.get_miou_png(Images)[2]
            # image3 = unet.get_miou_png(Images)[3]
            # image4 = unet.get_miou_png(Images)[4]
            # image5 = unet.get_miou_png(Images)[5]
            # cv2.imwrite(os.path.join(pred_dir,image_id+".png"), Images)
            # image7.save(os.path.join(pred_dir, image_id + ".png"))
            image1.save(os.path.join(pred_dir, image_id + ".png"))
            # image2.save(os.path.join(pred_dir2, image_id + ".png"))
            # image3.save(os.path.join(pred_dir3, image_id + ".png"))
            # image4.save(os.path.join(pred_dir4, image_id + ".png"))
            # image5.save(os.path.join(pred_dir5, image_id + ".png"))

        print("Get predict result done.")

    if miou_mode == 0 or miou_mode == 2:
        print("Get miou.")
        hist, IoUs, PA_Recall, Precision = compute_mIoU(gt_dir, pred_dir, image_ids, num_classes,
                                                        name_classes)  # 执行计算mIoU的函数
        print("Get miou done.")
        show_results(miou_out_path, hist, IoUs, PA_Recall, Precision, name_classes)