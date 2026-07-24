# 本周工作汇报

## 1. 本周工作概述

本周主要完成了以下工作：

1. 工作一:更改styleID
2. 工作二：阅读论文AdaIN/StyleID/SSP/ACID/omnistyle/omnistyle2
3. 工作三:复现SSP

## 2. 工作一：更改styleID

### 2.1 工作内容

1.风格融合adain_style_fusion_standalone.ipynb  

2.背景和主题不同风格：adain_spacial_control_auto_mask  

3.分离线稿和纹理：styleid_color_texture_dual_reference

### 2.2 实现过程

1.分别多次融合  
2.蒙版  
3.思路是：
将原来的一条风格路径拆成两条，color_style_img_path = "data/sty/color.png"texture_style_img_path = "data/sty/texture.png"。
为了减少纹理图中的颜色泄漏，可以把纹理参考图转成灰度，但保持三通道；颜色参考图里如果有很强的纹理，可以先模糊。
但是好像还是分不开

### 2.3 实验结果

实验结果如下：

adain_style_fusion_standalone

![实验结果](Images/fusion.png)

adain_spacial_control_auto_mask  

![实验结果](Images/spacial_control.png)

styleid_color_texture_dual_reference

![实验结果](Images/color_texture.png)

实验结果展示

### 2.4 遇到的问题

这里介绍遇到了什么问题，以及如何解决。

## 3. 工作二：读论文

### 3.1 工作内容

读论文：详细读了styleID/omnistyle/omnistyle2

效果见论文笔记

## 4. 工作二：复现SSP

### 4.1 工作内容

安装了4天啊啊啊终于好了

![运行效果](Images/SSP_result.png)

图 2：运行效果展示

速度非常慢，跑30张花了2小时

![运行效果](Images/sty.png)

![运行效果](Images/ssp.png)

![运行效果](Images/styleid.png)

## 5. 本周总结

不足：数据集没怎么看，而且数据集似乎没公开

## 6. 下周计划

旅游，没有计划