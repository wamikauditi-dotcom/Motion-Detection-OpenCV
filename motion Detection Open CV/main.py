
import cv2       # OpenCV
import time      # Delay
import imutils   # Resize image

cam = cv2.VideoCapture(1)  # Open camera
time.sleep(1)              # Wait for camera

firstFrame = None          # Store first frame
area = 500                 # Minimum object area

while True:
    _, img = cam.read()    # Read camera frame
    text = "Normal"        # Default status

    img = imutils.resize(img, width=1000)  # Resize frame
    grayImg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # Convert to gray
    gaussianImg = cv2.GaussianBlur(grayImg, (21, 21), 0)  # Remove noise

    if firstFrame is None:
        firstFrame = gaussianImg  # Save background frame
        continue

    imgDiff = cv2.absdiff(firstFrame, gaussianImg)  # Find frame difference

    threshImg = cv2.threshold(imgDiff, 25, 255, cv2.THRESH_BINARY)[1]  # Detect changes
    threshImg = cv2.dilate(threshImg, None, iterations=2)  # Fill gaps

    cnts = cv2.findContours(threshImg.copy(), cv2.RETR_EXTERNAL,
                            cv2.CHAIN_APPROX_SIMPLE)  # Find contours
    cnts = imutils.grab_contours(cnts)  # Extract contours

    for c in cnts:
        if cv2.contourArea(c) < area:  # Ignore small areas
            continue

        (x, y, w, h) = cv2.boundingRect(c)  # Get object position
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Draw box
        text = "Moving Object detected"  # Update status

    print(text)  # Display status

    cv2.putText(img, text, (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)  # Add text

    cv2.imshow("cameraFeed", img)  # Show camera feed

    key = cv2.waitKey(1) & 0xFF  # Read keyboard input
    if key == ord("q"):          # Press q to quit
        break

cam.release()              # Close camera
cv2.destroyAllWindows()    # Close all windows
