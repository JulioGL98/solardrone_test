import ultralytics
import os
import argparse
import cv2
import supervision as sv
from ultralytics import YOLO
from patchify import patchify, unpatchify
import math

def process_yolov8_detections(image, result, show_confidence):
    detections = sv.Detections.from_yolov8(result)

    detections = detections[detections.confidence > conf]

    confidences = [f"{confidence:0.2f}" for confidence in detections.confidence]
    image = box_annotator.annotate(
        scene=image, 
        detections=detections, 
        labels=confidences,
        skip_label=show_confidence
    )    
    return image

def fix_image(image, window_size):
    #To allow the division of the image by patches, the dimensions must match the window size
    if not isinstance(image.shape[0] / window_size, int):
        fixed_height_scale = math.ceil(image.shape[0] / window_size)
        image = cv2.resize(image, (int(fixed_height_scale*window_size/image.shape[0]*image.shape[1]), fixed_height_scale*window_size))
        #Add horizontal padding
        if not isinstance(image.shape[1] / window_size, int):
            image= cv2.copyMakeBorder(image,0,0,0,math.ceil(image.shape[1] / window_size)*window_size-image.shape[1],cv2.BORDER_CONSTANT,value=[0,0,0])
    return image

def process_large_image(image, window_size, show_confidence):
    step=int(window_size)

    #Resize and add padding to the image to allow the detection by patches
    image = fix_image(image, window_size)

    #Divide the image in window_size x window_size patches
    patches = patchify(image, (window_size, window_size, 3), step=step)

    #Iterate and perform a detection to every generated patch
    for i in range(patches.shape[0]):
        for j in range(patches.shape[1]):
            patch = patches[i, j, 0]
            num = i * patches.shape[1] + j

            result = model(patch, verbose = False)[0]

            patch = process_yolov8_detections(patch, result, show_confidence)

            if show_detection:
                cv2.imshow("yolov8", patch)
            key = cv2.waitKey(100)
            if save_patches:
                cv2.imwrite(f"./patches/patch_{num}.jpg", patch)

            patches[i, j, 0] = patch

            if key == 27: #if "esc" is pressed, exit loop
                cv2.destroyAllWindows()
                break

        if key == 27: #if "esc" is pressed, exit loop
            cv2.destroyAllWindows()
            break

    #Reconstruct full image with predictions
    reconstructed_image = unpatchify(patches, image.shape)
    assert (reconstructed_image == image).all()

    return reconstructed_image

if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument('--task', type=str, default='predict', help='train/val/predict') 
    parser.add_argument('--model', type=str, default='yolov8m.pt', help='pretrained yolov8 model (yolov8n/yolov8s/yolov8m/yolov8l/yolov8x)')  
    parser.add_argument('--weights', type=str, default='./weights/FINAL_yolov8m.pt', help='model weights location')  
    parser.add_argument('--data', type=str, default='./setThermal/data.yaml', help='dataset data file location')  
    parser.add_argument('--source', type=str, default='./image.jpg', help='predict file path') 
    parser.add_argument('--epochs', type=int, default=150, help='number of epochs to train')  
    parser.add_argument('--conf', type=float, default=0.5, help='confidence to display detections')  
    parser.add_argument('--save-patches', action='store_true', help='save generated patches')
    parser.add_argument('--show-detection', action='store_true', help='display detections')
    parser.add_argument('--large-image', action='store_true', help='detect a large image (with a sliding window of 512x512 [by default])')
    parser.add_argument('--window-size', type=int, default=512, help='window size for large images')
    parser.add_argument('--show-confidence', action='store_false', help='display confidence scores for the detections')

    opt = parser.parse_args()
    task, model, data, source, epochs, weights, conf, save_patches, show_detection, large_image, window_size, show_confidence = \
        opt.task, opt.model, opt.data, opt.source, opt.epochs, opt.weights, opt.conf, opt.save_patches, opt.show_detection, opt.large_image, opt.window_size, opt.show_confidence

    ultralytics.checks()

    if task == "train":
        os.system('yolo train model='+str(model)+' data='+str(data)+' epochs='+str(epochs)+' imgsz=640')
    elif task == "val":
        os.system('yolo detect val model='+str(weights)+' data='+str(data))
    else:   
        model = YOLO(weights)
        box_annotator = sv.BoxAnnotator(thickness=1, text_thickness=1, text_scale=0.5) 
        image = cv2.imread(source)

        if large_image:
            reconstructed_image = process_large_image(image, window_size, show_confidence)

            cv2.imwrite(f"./patches/reconstructed.tif", reconstructed_image)
            if show_detection:
                cv2.imshow("yolov8", cv2.resize(cv2.imread(f"./patches/reconstructed.tif"), (int(720/reconstructed_image.shape[0]*reconstructed_image.shape[1]), 720)))
                cv2.waitKey(0) #display image until pressingg "esc"

        else:
            result = model(image, verbose = False)[0]
            image = process_yolov8_detections(image, result, show_confidence)

            cv2.imwrite(f"./detection.jpg", image)
            if show_detection:
                cv2.imshow("detection.jpg", image)
                cv2.waitKey(0) #display image until pressingg "esc"
