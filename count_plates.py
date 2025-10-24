import cv2
import numpy as np

# Load the image
image = cv2.imread("plates.jpeg")  # Make sure the image is in the same folder

if image is None:
    raise FileNotFoundError("Image not found! Place plates.jpeg in the same folder.")

# Resize for easier processing (optional)
image = cv2.resize(image, (800, 600))

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Apply Gaussian Blur to reduce noise
blurred = cv2.GaussianBlur(gray, (7, 7), 0)

# Detect edges using Canny
edges = cv2.Canny(blurred, 50, 150)

# Dilate edges to connect gaps
kernel = np.ones((3, 3), np.uint8)
edges = cv2.dilate(edges, kernel, iterations=1)

# Find contours
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

plate_count = 0

for cnt in contours:
    area = cv2.contourArea(cnt)
    # Filter small areas to avoid noise
    if area > 2000:
        plate_count += 1
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

# Display the plate count
cv2.putText(image, f"Plates Count: {plate_count}", (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

# Show the result
cv2.imshow("Detected Plates", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Save output
cv2.imwrite("plates_detected.jpeg", image)

print(f"Total Plates Detected: {plate_count}")
