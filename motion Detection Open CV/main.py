
import cv2
import time
import imutils

cam = cv2.VideoCapture(0)
time.sleep(2)

firstFrame = None
area = 2000

# Capture stable background
for i in range(30):
    ret, img = cam.read()

    if ret:
        img = imutils.resize(img, width=1000)
        grayImg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        firstFrame = cv2.GaussianBlur(grayImg, (21, 21), 0)

print("Background captured!")

while True:
    ret, img = cam.read()

    if not ret:
        print("Camera not detected!")
        break

    img = imutils.resize(img, width=1000)
    grayImg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gaussianImg = cv2.GaussianBlur(grayImg, (21, 21), 0)

    # Compare with background
    imgDiff = cv2.absdiff(firstFrame, gaussianImg)

    threshImg = cv2.threshold(imgDiff, 35, 255, cv2.THRESH_BINARY)[1]
    threshImg = cv2.dilate(threshImg, None, iterations=2)

    cnts = cv2.findContours(threshImg.copy(), cv2.RETR_EXTERNAL,
                            cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)

    text = "Normal"

    for c in cnts:
        if cv2.contourArea(c) < area:
            continue

        x, y, w, h = cv2.boundingRect(c)

        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

        text = "Moving Object Detected"

    print(text)

    cv2.putText(img, text, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.imshow("Motion Detection", img)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()
