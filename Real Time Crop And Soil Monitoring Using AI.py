EXP 3_ Filtering Technique

# Install necessary libraries
!pip install opencv-python-headless matplotlib numpy

# Import libraries
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Function to add salt-and-pepper noise
def add_salt_and_pepper_noise(image, prob):
    noisy_image = cv2.imread("/content/cameraman.png", cv2.IMREAD_GRAYSCALE)  # Copy the original image to avoid overwriting
    row, col = image.shape
    num_salt = np.ceil(prob * row * col * 0.5).astype(int)
    num_pepper = np.ceil(prob * row * col * 0.5).astype(int)

    # Add salt (white pixels)
    salt_coords = [np.random.randint(0, i, num_salt) for i in image.shape]
    noisy_image[salt_coords[0], salt_coords[1]] = 255

    # Add pepper (black pixels)
    pepper_coords = [np.random.randint(0, i, num_pepper) for i in image.shape]
    noisy_image[pepper_coords[0], pepper_coords[1]] = 0

    return noisy_image

# Function to apply filters
def apply_filters_with_noise(image_path, noise_prob=0.02):
    # Read the input image
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"Error: Unable to load image at {image_path}")
        return

    # Add salt-and-pepper noise
    noisy_image = add_salt_and_pepper_noise(image, noise_prob)

    # Noise removal using median filter
    median_filtered = cv2.medianBlur(noisy_image, 3)

    # Noise removal using average filter
    average_filtered = cv2.blur(noisy_image, (3, 3))

    # Sharpening Filter
    sharpening_kernel = np.array([[-1, -1, -1],
                                   [-1,  9, -1],
                                   [-1, -1, -1]])
    sharpened = cv2.filter2D(image, -1, sharpening_kernel)

    # Display results
    plt.figure(figsize=(15, 8))

    # Original Image
    plt.subplot(2, 3, 1)
    plt.imshow(image, cmap='gray')
    plt.title("Original Image")
    plt.axis('off')

    # Salt-and-Pepper Noise
    plt.subplot(2, 3, 2)
    plt.imshow(noisy_image, cmap='gray')
    plt.title("Salt-and-Pepper Noise")
    plt.axis('off')

    # Median Filtered
    plt.subplot(2, 3, 3)
    plt.imshow(median_filtered, cmap='gray')
    plt.title("Median Filtered")
    plt.axis('off')

    # Average Filtered
    plt.subplot(2, 3, 4)
    plt.imshow(average_filtered, cmap='gray')
    plt.title("Average Filtered")
    plt.axis('off')

    # Sharpened Image
    plt.subplot(2, 3, 5)
    plt.imshow(sharpened, cmap='gray')
    plt.title("Sharpened")
    plt.axis('off')

    plt.tight_layout()
    plt.show()

# Test the function (update with your file path)
apply_filters_with_noise("/content/cameraman.png", noise_prob=0.02)