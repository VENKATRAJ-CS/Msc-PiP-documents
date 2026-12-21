import cv2
import os

input_folder = "Input_Images"
output_folder = "Enhanced_Images"

os.makedirs(output_folder, exist_ok=True)

if not os.path.exists(input_folder):
    print("Error: Input_Images folder not found!")
    exit()

image_files = [
    file for file in os.listdir(input_folder)
    if file.lower().endswith((".jpg", ".jpeg", ".png"))
]

if len(image_files) == 0:
    print("No images found in Input_Images folder!")
    exit()

print("Total images found:", len(image_files))


def histogram_equalization(image):

    ycrcb = cv2.cvtColor(
        image, cv2.COLOR_BGR2YCrCb
    )

    y, cr, cb = cv2.split(ycrcb)

    y_equalized = cv2.equalizeHist(y)

    result = cv2.merge(
        (y_equalized, cr, cb)
    )

    enhanced = cv2.cvtColor(
        result, cv2.COLOR_YCrCb2BGR
    )

    return enhanced


for index, filename in enumerate(image_files[:2], start=1):

    image_path = os.path.join(
        input_folder, filename
    )

    original = cv2.imread(image_path)

    if original is None:
        print("Unable to read:", filename)
        continue

    print("\nProcessing:", filename)

    gray = cv2.cvtColor(
        original, cv2.COLOR_BGR2GRAY
    )

    enhanced = histogram_equalization(original)

    gray_path = os.path.join(
        output_folder,
        f"Grayscale_Image{index}.jpg"
    )

    enhanced_path = os.path.join(
        output_folder,
        f"Histogram_Image{index}.jpg"
    )

    cv2.imwrite(gray_path, gray)
    cv2.imwrite(enhanced_path, enhanced)

    print("Grayscale saved:", gray_path)
    print("Histogram output saved:", enhanced_path)

    cv2.imshow(
        f"Original Image {index}",
        original
    )

    cv2.imshow(
        f"Grayscale Image {index}",
        gray
    )

    cv2.imshow(
        f"Original vs Histogram - Input {index}",
        original
    )

    cv2.imshow(
        f"Histogram Enhanced Image {index}",
        enhanced
    )


print("\n================================")
print("IMAGE ENHANCEMENT COMPLETED!")
print("================================")

print("Grayscale conversion successful.")
print("Histogram Equalization successful.")
print("All output images saved successfully.")

print("\nPress any key on an image window to close.")

cv2.waitKey(0)
cv2.destroyAllWindows()