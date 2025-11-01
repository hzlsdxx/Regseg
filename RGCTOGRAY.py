from PIL import Image
import numpy as np
import cv2
import os
path1 = r"F:\biye\expoesed rebar Data\label"
list1 = os.listdir(path1)
for i in list1:
    img = cv2.imread(os.path.join(path1,i)) # 填要转换的图片存储地址
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(os.path.join(path1,i),img) # 填转换后的图片存储地址，若在同一目录，则注意不要重名
