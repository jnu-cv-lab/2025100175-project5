import cv2
import numpy as np

def create_test_image():
    
    img = np.zeros((600, 600, 3), dtype=np.uint8)

   
    cv2.rectangle(img, (150, 150), (450, 450), (0, 255, 0), 3)

    
    cv2.circle(img, (300, 300), 100, (255, 0, 0), 3)

   
    cv2.line(img, (100, 100), (500, 100), (0, 255, 255), 2)
    cv2.line(img, (100, 200), (500, 200), (0, 255, 255), 2)

    
    cv2.line(img, (200, 350), (200, 550), (0, 0, 255), 2)
    cv2.line(img, (100, 450), (300, 450), (0, 0, 255), 2)

    return img

def apply_similarity_transform(img):
 
    
    center = (img.shape[1] // 2, img.shape[0] // 2)
    
    rotation_matrix = cv2.getRotationMatrix2D(center, angle=30, scale=0.8)
   
    transformed_img = cv2.warpAffine(img, rotation_matrix, (img.shape[1], img.shape[0]))
    return transformed_img

def apply_affine_transform(img):
   
    rows, cols, _ = img.shape
    pts1 = np.float32([[50, 50], [200, 50], [50, 200]])
    pts2 = np.float32([[10, 100], [200, 50], [100, 250]])

   
    matrix = cv2.getAffineTransform(pts1, pts2)
   
    transformed_img = cv2.warpAffine(img, matrix, (cols, rows))
    return transformed_img

def apply_perspective_transform(img):
  
    rows, cols, _ = img.shape
    pts1 = np.float32([[50, 50], [550, 50], [50, 550], [550, 550]])
    pts2 = np.float32([[100, 100], [500, 50], [50, 500], [550, 550]])

    
    matrix = cv2.getPerspectiveTransform(pts1, pts2)
    
    transformed_img = cv2.warpPerspective(img, matrix, (cols, rows))
    return transformed_img


if __name__ == "__main__":
    
    original_img = create_test_image()
    cv2.imshow('1. Original Image', original_img)

    
    similarity_img = apply_similarity_transform(original_img)
    cv2.imshow('2. Similarity Transform (Rotate + Scale)', similarity_img)

   
    affine_img = apply_affine_transform(original_img)
    cv2.imshow('3. Affine Transform (Shear)', affine_img)

   
    perspective_img = apply_perspective_transform(original_img)
    cv2.imshow('4. Perspective Transform', perspective_img)

    
    print("按任意键关闭所有窗口...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()